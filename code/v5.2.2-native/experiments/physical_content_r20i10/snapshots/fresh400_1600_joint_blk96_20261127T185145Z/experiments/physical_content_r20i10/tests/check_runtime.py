"""Exercise the production whole-model, training, CFG and disk-resume paths."""
import copy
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
from experiments.physical_content_r20i9_2.physical_content.native_reference import NativeWanReference
from experiments.physical_content_r20i9_2.physical_content.conditions import swap_reasoning
from experiments.physical_content_r20i10.physical_content.factory import build_runtime
from experiments.physical_content_r20i10.runtime import TrainingSession, sigma_for
from experiments.physical_content_r20i10.sampling import sample
from experiments.physical_content_r20i10.train import save
from experiments.physical_content_r20i10.infer import checkpoint_config


class FixtureData:
    def __init__(self):
        self.latent, self.text = torch.randn(1, 48, 4, 4, 4), torch.randn(5, 32)

    def __len__(self):
        return 1600

    def get(self, index, device):
        return dict(id=f'fixture{index:04d}', caption='A person bends a flexible rod.',
            latent=(self.latent + index*.0001).to(device), text=self.text.to(device),
            times=torch.tensor([[0., .2, .4, .6]], device=device),
            valid=torch.ones(4, 4, device=device))


class FixtureEvidence:
    def __init__(self):
        self.words = 'The flexible rod bends without breaking under an applied force.'.split()
        self.native = torch.randn(len(self.words), 64)

    def input(self, sample, drop=False):
        return dict(relations=[''] if drop else [' '.join(self.words)],
                    word_strings=[] if drop else self.words, native_condition=self.native)


def main():
    warnings.filterwarnings('ignore', message='User provided device_type of .cuda., but CUDA is not available.*')
    torch.set_num_threads(2)
    torch.manual_seed(1127110)
    wm.flash_attention = cpu_attention
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        '/home/liuzhirui/model/Qwen3-VL/Qwen3-VL-8B-Instruct', local_files_only=True)
    official = wm.WanModel(model_type='ti2v', in_dim=48, out_dim=48, dim=64,
        ffn_dim=128, freq_dim=16, text_dim=32, num_heads=4, num_layers=30, text_len=8)
    with torch.no_grad():
        official.head.head.weight.normal_(0, .1)
    language = foundation(vocab_size=max(tokenizer.get_vocab().values()) + 1)
    cfg = json.loads((HERE/'configs/run.json').read_text())
    cfg['model'].update(wan_width=64, qwen_width=256)
    data, evidence = FixtureData(), FixtureEvidence()
    null_text = torch.randn(5, 32)

    def fresh():
        return build_runtime(cfg, 'cpu', wan=copy.deepcopy(official),
                             text_model=copy.deepcopy(language), tokenizer=tokenizer)

    model, tokenize = fresh()
    initial = data.get(0, 'cpu')
    condition = evidence.input(initial)
    reference = NativeWanReference(copy.deepcopy(official))
    equalities = {}
    model.eval()
    for dtype in (torch.float32, torch.bfloat16):
        with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16,
            enabled=dtype == torch.bfloat16, cache_enabled=False):
            prepared = model.prepare_content(condition, initial['text'],
                video_times=initial['times'], target_request=initial['caption'],
                source_tokens=tokenize(condition))
            official_content = reference.prepare_content({}, initial['text'],
                video_times=initial['times'], target_request=initial['caption'])
            actual = model(initial['latent'], .6, prepared)
            expected = reference(initial['latent'], .6, official_content)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            equalities[str(dtype)] = True
    del reference, prepared, actual, expected
    session = TrainingSession(model, cfg['train'], cfg['loss'], data, evidence, tokenize,
                              null_text, autocast=True)
    first = session.step()
    assert first['gradients']['physical_interface'] > 0
    assert first['gradients']['native_physical_blocks'] > 0
    with tempfile.TemporaryDirectory(prefix='r20it10_runtime_') as tmp:
        folder = Path(tmp)
        torch.save(session.record(), folder/'resume.pt')
        record = torch.load(folder/'resume.pt', weights_only=True)
        continued = session.step()
        restored_model, restored_tokenizer = fresh()
        restored = TrainingSession(restored_model, cfg['train'], cfg['loss'], data, evidence,
                                   restored_tokenizer, null_text, autocast=True)
        restored.restore(record)
        optimizer_steps = {k: v['step'].clone() for k, v in record['optimizer']['state'].items()}
        replay = restored.step()
        assert continued == replay, (continued, replay)
        for key, step in optimizer_steps.items():
            torch.testing.assert_close(record['optimizer']['state'][key]['step'], step, atol=0, rtol=0)
        actual_params = session.model.learned_checkpoint()['parameters']
        replay_params = restored.model.learned_checkpoint()['parameters']
        for name in actual_params:
            torch.testing.assert_close(actual_params[name], replay_params[name], atol=0, rtol=0)
        assert all(v > 0 for v in continued['gradients'].values()), continued['gradients']
        del restored, restored_model, actual_params, replay_params, record
        # Header/cursor fixtures exercise the real save and phase branches;
        # they are not reported as100/400 trained model updates.
        for update in (100, 200, 300, 400):
            session.completed, session.cursor = update, update*4
            save(session, folder)
            saved = torch.load(folder/f'step{update:04d}.pt', weights_only=True)
            assert checkpoint_config(saved, final_only=False) == cfg
            if update == 400:
                assert checkpoint_config(saved) == cfg
            del saved
        assert (folder/'latest.pt').samefile(folder/'step0400.pt')
        assert not (folder/'step0100.pt').samefile(folder/'step0400.pt')
        session.completed, session.cursor = 200, 800
        phase = session.step()
        assert phase['update'] == 201 and phase['phase'] == 'joint_convergence'
    assert session.arms.count('joint_null') == 80
    assert session.arms[:800].count('joint_null') == session.arms[800:].count('joint_null') == 40
    for update in range(1, 401):
        bins = [int(float((sigma_for(cfg['train'], update, i)-.001)/.998)*4) for i in range(4)]
        assert sorted(bins) == [0, 1, 2, 3]
    assert all(p.grad is None and not p.requires_grad for p in model.extractor.foundation.parameters())
    assert all(not p.requires_grad for b in model.wan.blocks for p in b.cross_attn.parameters())
    model.eval().requires_grad_(False)
    donor_words = 'Water freezes into a rigid solid in a cold container.'.split()
    donor = dict(relations=[' '.join(donor_words)], word_strings=donor_words,
                 native_condition=torch.randn(len(donor_words), 64), sample='donor')
    swapped = swap_reasoning(condition, donor)
    outputs = {}
    for mode in model.modes:
        outputs[mode] = sample(model, initial['latent'], swapped if mode == 'reasoning_swapped' else condition,
            {'relations':['']}, initial['text'], null_text, dict(steps=3, shift=5., cfg=5.),
            video_times=initial['times'], target_request=initial['caption'], tokenizer=tokenize, mode=mode)
        assert outputs[mode].shape == initial['latent'].shape and torch.isfinite(outputs[mode]).all()
    effects = {mode: float((value-outputs['normal']).square().mean().sqrt())
               for mode, value in outputs.items() if mode != 'normal'}
    assert all(v > 0 for v in effects.values()), effects
    report = dict(status='passed_actual_small_runtime_checks', model_schema=cfg['version'],
        whole_model_initial_native_equality=equalities, exact_adam_disk_resume=True,
        checkpoint_milestones=[100,200,300,400], phase201_tested=True, joint_null_examples=80,
        whole_video_sigma_stratification=True, generation_gradients=continued['gradients'],
        same_sampler_controls=effects, original_qwen_and_caption_frozen=True,
        fixture_trained_updates=3, full_size_gpu_checked=False, physical_quality_gain_proven=False,
        formal_training_submitted=False)
    (HERE/'reports/runtime_checks.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
