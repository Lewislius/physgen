"""Exercise actual IT9.2 training, disk resume and physical-R interventions."""
import copy
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
import warnings

import torch

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.physical_content_r20i9_2.tests.foundations import foundation, cpu_attention, wm
from experiments.physical_content_r20i9_2.physical_content.factory import build_runtime
from experiments.physical_content_r20i9_2.physical_content.conditions import WholeSourceConditionTokenizer, swap_reasoning
from experiments.physical_content_r20i9_2.runtime import TrainingSession
from experiments.physical_content_r20i9_2.sampling import sample
from experiments.physical_content_r20i9_2.train import save
from experiments.physical_content_r20i9_2.infer import checkpoint_config


class FixtureData:
    def __init__(self):
        self.latent, self.text = torch.randn(1, 48, 4, 4, 4), torch.randn(5, 32)

    def __len__(self):
        return 1600

    def get(self, index, device):
        return dict(id=f'fixture{index:04d}', caption='A person bends a flexible rod.',
            latent=(self.latent + index * .0001).to(device), text=self.text.to(device),
            times=torch.tensor([[0., .2, .4, .6]], device=device),
            valid=torch.ones(4, 4, device=device))


class FixtureEvidence:
    def __init__(self):
        self.words = 'The flexible rod bends without breaking.'.split()
        self.native = torch.randn(len(self.words), 64)

    def input(self, sample, drop=False):
        return dict(relations=[''] if drop else [' '.join(self.words)],
            word_strings=[] if drop else self.words, native_condition=self.native)


class FixtureKnowledge:
    def attach(self, evidence, sample):
        return dict(evidence, phys_law='Elastic deformation can reverse after removing a sufficiently small force.')


def main():
    warnings.filterwarnings('ignore', message='User provided device_type of .cuda., but CUDA is not available.*')
    torch.set_num_threads(2)
    torch.manual_seed(112793)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        '/home/liuzhirui/model/Qwen3-VL/Qwen3-VL-8B-Instruct', local_files_only=True)
    condition = WholeSourceConditionTokenizer(tokenizer, device='cpu')
    wm.flash_attention = cpu_attention
    official = wm.WanModel(model_type='ti2v', in_dim=48, out_dim=48, dim=64,
        ffn_dim=128, freq_dim=16, text_dim=32, num_heads=4, num_layers=30, text_len=8)
    with torch.no_grad():
        official.head.head.weight.normal_(0, .1)
    language = foundation(vocab_size=max(tokenizer.get_vocab().values()) + 1)
    cfg = json.loads((HERE / 'configs/run.json').read_text())
    cfg['model'].update(wan_width=64, qwen_width=256)

    def fresh():
        model, built = build_runtime(cfg, device='cpu', wan=copy.deepcopy(official),
            text_model=copy.deepcopy(language), tokenizer=tokenizer)
        assert built.normal.chat_template == condition.normal.chat_template
        return model

    data, evidence, knowledge = FixtureData(), FixtureEvidence(), FixtureKnowledge()
    null_text = torch.randn(5, 32)

    def session():
        return TrainingSession(fresh(), cfg['train'], cfg['loss'], data, evidence,
            condition, null_text, autocast=False, physical_knowledge=knowledge)

    actual = session()
    first = actual.step()
    assert first['cursor'] == 4 and first['gradients']['physical_interface'] > 0
    with tempfile.TemporaryDirectory(prefix='it9_2_runtime_') as temporary:
        folder = Path(temporary)
        torch.save(actual.record(), folder / 'resume.pt')
        record = torch.load(folder / 'resume.pt', weights_only=True, map_location='cpu')
        continued = actual.step()
        restored = session()
        restored.restore(record)
        steps = {key: value['step'].clone() for key, value in record['optimizer']['state'].items()}
        replay = restored.step()
        assert continued == replay
        for key, value in steps.items():
            torch.testing.assert_close(record['optimizer']['state'][key]['step'], value, atol=0, rtol=0)
        for name, value in actual.model.learned_checkpoint()['parameters'].items():
            torch.testing.assert_close(value, restored.model.learned_checkpoint()['parameters'][name], atol=0, rtol=0)
        third = actual.step()
        assert set(third['gradients']) == set(cfg['train']['peak_lrs'])
        assert all(value > 0 for value in third['gradients'].values()), third['gradients']
        assert actual.arms.count('joint_null') == 80 and sum(actual.law_arms) == 1520
        for start in (0, 800):
            assert actual.arms[start:start + 800].count('joint_null') == 40
        # Relabel the fixture cursor to exercise the real second-phase LR and
        # sample lookup. This performs one phase201 update, not201 updates.
        actual.completed, actual.cursor = 200, 800
        phase = actual.step()
        assert phase['update'] == 201 and phase['cursor'] == 804
        assert phase['phase'] == 'joint_convergence'
        for group in actual.optimizer.param_groups:
            peak = cfg['train']['peak_lrs'][group['role']]
            assert 0 < group['lr'] <= peak
        actual.completed, actual.cursor = 200, 800
        save(actual, folder)
        try:
            checkpoint_config(torch.load(folder / 'step0200.pt', weights_only=True))
        except ValueError:
            pass
        else:
            raise AssertionError('Inference accepted an incomplete phase checkpoint')
        actual.completed, actual.cursor = 400, 1600
        save(actual, folder)
        assert checkpoint_config(torch.load(folder / 'step0400.pt', weights_only=True)) == cfg
        assert (folder / 'latest.pt').samefile(folder / 'step0400.pt')
        assert not (folder / 'latest.pt').samefile(folder / 'step0200.pt')
    assert all(p.grad is None and not p.requires_grad for p in actual.model.extractor.foundation.parameters())
    assert not any(p.requires_grad for b in actual.model.wan.blocks for p in b.cross_attn.parameters())
    model = actual.model.eval().requires_grad_(False)
    target = knowledge.attach(evidence.input(None), None)
    donor_lines = ['Water freezes inside a cold container.']
    donor = dict(relations=donor_lines, word_strings=donor_lines[0].split(),
        native_condition=torch.randn(len(donor_lines[0].split()), 64), sample='donor')
    swapped = swap_reasoning(target, donor)
    request = data.get(0, 'cpu')['caption']
    times, noise = data.get(0, 'cpu')['times'], torch.randn_like(data.latent)
    target_tokens = condition(target, target_request=request, presentation_seconds=.6)
    donor_tokens = condition(swapped, target_request=request, presentation_seconds=.6)
    combined = replace(donor_tokens, contextual=target_tokens.contextual)
    with torch.no_grad():
        prepared = model.prepare_content(swapped, data.text, video_times=times,
            target_request=request, source_tokens=combined, mode='physical_reasoning_swapped')
        without_law = model.prepare_content(swapped, data.text, video_times=times,
            target_request=request, source_tokens=combined, mode='physical_reasoning_swapped_no_law')
        target_extracted = model.extractor(target_tokens)
        torch.testing.assert_close(prepared['source'][0][3], target_extracted['contextual'], atol=0, rtol=0)
        assert prepared['source'][0][4] is not None and without_law['source'][0][4] is None
        expected_physical, _, _ = model.extractor._read(combined.physical, model.extractor.physical_queries)
        torch.testing.assert_close(prepared['source'][0][0], expected_physical, atol=0, rtol=0)
        complete_swap=model.prepare_content(swapped,data.text,video_times=times,
            target_request=request,source_tokens=donor_tokens,mode='reasoning_swapped')
        donor_extracted=model.extractor(donor_tokens)
        torch.testing.assert_close(complete_swap['source'][0][3],donor_extracted['contextual'],atol=0,rtol=0)
        assert not torch.equal(complete_swap['source'][0][3],target_extracted['contextual'])
    results = {}
    for mode in ('normal', 'physical_temporal_evidence_off',
                 'reasoning_swapped', 'reasoning_swapped_no_law'):
        result = sample(model, noise, target if mode in (
            'normal', 'physical_temporal_evidence_off') else swapped,
            {'relations': ['']}, data.text, null_text, dict(steps=2, shift=5., cfg=5.),
            video_times=times, target_request=request, tokenizer=condition, mode=mode)
        assert result.shape == noise.shape and bool(torch.isfinite(result).all())
        results[mode] = result
    assert not torch.equal(results['normal'], results['reasoning_swapped'])
    from experiments.physical_content_r20i9_2.evaluate_run import validate_native_reference,native_reference,stages
    from experiments.physical_content_r20i9_2.evaluation_inputs import protocol, make_plan
    reference, cases = protocol('videophy40')
    temporal_plan=make_plan(cfg,reference,cases,Path('/unused-final.pt'),
        'videophy40','physical_temporal_evidence_off')
    assert temporal_plan['state_feedback_enabled'] is True
    assert temporal_plan['joint_process_evidence_enabled'] is False
    expected = make_plan(cfg, reference, cases, Path('/unused-final.pt'),
        'videophy40', 'native_reference', use_phys_law=False)
    manifest = json.loads((Path(cfg['evaluation']['native_reference_dir']) / 'manifest.json').read_text())
    validate_native_reference(manifest, expected)
    reference,short=protocol('videophy40',prompt_variant='original')
    expected_short=make_plan(cfg,reference,short,Path('/unused-final.pt'),
        'videophy40','native_reference',use_phys_law=False,prompt_variant='original')
    legacy=json.loads((Path(cfg['evaluation']['native_reference_dirs']['original'])/'manifest.json').read_text())
    validate_native_reference(legacy,expected_short)
    with tempfile.TemporaryDirectory(prefix='it9_2_reuse_') as temporary:
        for variant in ('expanded','original'):
            destination=Path(temporary)/variant;destination.mkdir()
            native_reference(Path('/unused-final.pt'),destination,cfg,variant)
            assert (destination/'native_reference40').is_symlink()
    schedule=stages()
    for variant in ('expanded','original'):
        selected=[stage for stage in schedule if stage['prompt_variant']==variant]
        assert len(selected)==2+len(cfg['evaluation']['controls'])
        assert [stage['mode'] for stage in selected[2:]]==cfg['evaluation']['controls']
    changed = copy.deepcopy(manifest)
    changed['sampling']['cfg'] = 6.
    try:
        validate_native_reference(changed, expected)
    except ValueError:
        pass
    else:
        raise AssertionError('A changed scientific protocol was accepted as native reference')
    report = dict(status='passed_actual_IT9_2_runtime_interfaces', synthetic_small_foundations=True,
        real_session_update_labels=[1, 2, 3, 201], replayed_update=2,
        original1600_batch4_joint1520_null80=True, law_in_all1520_joint_conditions=True,
        model_schema=actual.model.schema, actual_optimizer_roles=sorted(cfg['train']['peak_lrs']),
        process_recipe=cfg['loss']['process'],
        all_declared_optimizer_roles_receive_gradients=True, disk_resume_next_update_exact=True,
        phase_and_final_checkpoint_contract_checked=True,
        physical_R_swap_holds_target_semantic_MQ_exact=True,
        primary_whole_R_swap_changes_both_views_under_target_request=True,
        physical_R_swap_without_law_executes_no_law=True,
        actual_two_step_two_pass_CFG_finite=True, both_native_reference_input_protocols_verified=True,
        quality_or_PC_SA_gain_proven=False)
    (HERE / 'reports/runtime_checks.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
