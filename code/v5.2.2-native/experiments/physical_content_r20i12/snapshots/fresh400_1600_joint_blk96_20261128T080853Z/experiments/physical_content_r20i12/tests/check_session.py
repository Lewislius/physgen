"""Exercise candidate training conditions, generation loss and exact resume."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import warnings

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.physical_content_r20i9_2.tests.foundations import foundation, cpu_attention, wm
from experiments.physical_content_r20i10.tests.check_runtime import FixtureData, FixtureEvidence
from experiments.physical_content_r20i12.physical_content.factory import build_runtime
from experiments.physical_content_r20i12.runtime import TrainingSession, backward_objectives, role
from experiments.physical_content_r20i11.sampling import sample
from experiments.physical_content_r20i11.physical_content.process_correspondence import process_correspondence_loss
from experiments.physical_content_r20i9_2.physical_content.conditions import source_condition
from experiments.physical_content_r20i7.physical_content.objectives import flow_task, full_video_objective, reconstruct_clean


def main():
    warnings.filterwarnings('ignore', message='User provided device_type of .cuda., but CUDA is not available.*')
    torch.set_num_threads(2)
    torch.manual_seed(1128114)
    wm.flash_attention = cpu_attention
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        '/home/liuzhirui/model/Qwen3-VL/Qwen3-VL-8B-Instruct', local_files_only=True)
    cfg = json.loads((ROOT/'experiments/physical_content_r20i12/configs/candidate.json').read_text())
    cfg['model'].update(wan_width=64, qwen_width=256)
    native = wm.WanModel(model_type='ti2v', in_dim=48, out_dim=48, dim=64,
        ffn_dim=128, freq_dim=16, text_dim=32, num_heads=4, num_layers=30, text_len=8)
    with torch.no_grad(): native.head.head.weight.normal_(0, .1)
    language = foundation(vocab_size=max(tokenizer.get_vocab().values()) + 1)
    class CaptionFixtureData(FixtureData):
        def get(self, index, device='cuda'):
            item = super().get(index, device)
            item.update(native_caption=' '.join(item['caption'].split()[:5]),
                        caption_variant='first_sentence')
            return item
    data, evidence, null = CaptionFixtureData(), FixtureEvidence(), torch.randn(3, 32)

    def fresh():
        model, tokenize = build_runtime(cfg, 'cpu', wan=copy.deepcopy(native),
                                       text_model=copy.deepcopy(language), tokenizer=tokenizer)
        return TrainingSession(model, cfg['train'], cfg['loss'], data, evidence, tokenize, null)

    session = fresh()
    first = session.step()
    assert first['gradients']['physical_interface'] > 0 and first['process'] > 0
    with tempfile.TemporaryDirectory(prefix='it12_session_') as tmp:
        path = Path(tmp)/'state.pt'
        torch.save(session.record(), path)
        saved = torch.load(path, weights_only=True)
        continuation = session.step()
        restored = fresh()
        restored.restore(saved)
        replay = restored.step()
        assert continuation == replay, (continuation, replay)
        restored_parameters = restored.model.learned_checkpoint()['parameters']
        for name, value in session.model.learned_checkpoint()['parameters'].items():
            torch.testing.assert_close(restored_parameters[name],
                                       value, atol=0, rtol=0)
    assert all(continuation['gradients'][key] > 0 for key in continuation['gradients'])
    # Verify the actual whole-model process gradient reaches physical modules
    # through native blocks, while native LoRA keeps its generation-only gradient.
    session.optimizer.zero_grad(set_to_none=True)
    item = data.get(0, 'cpu')
    condition = source_condition(evidence.input(item))
    task = flow_task(item['latent'], torch.randn_like(item['latent']), .6)
    with torch.autocast('cpu', dtype=torch.bfloat16, cache_enabled=False):
        prepared = session.model.prepare_content(condition, item['text'], video_times=item['times'],
            target_request=item['native_caption'], source_tokens=session.tokenizer(condition))
        prediction = session.model(task.noisy, .6, prepared)
        generation, _ = full_video_objective(prediction, task, item['valid'],
                                             **cfg['loss']['generation'])
        process = process_correspondence_loss(reconstruct_clean(task, prediction),
            item['latent'], item['valid'], grid=cfg['loss']['process']['grid'],
            temperature=cfg['loss']['process']['temperature'])
    native_parameters = [p for name, p in session.named.items()
              if p.requires_grad and role(name) == 'native_video_lora']
    expected_native = torch.autograd.grad(generation, native_parameters, retain_graph=True)
    torch.autograd.backward(process * .1, inputs=session.physical_parameters, retain_graph=True)
    assert all(p.grad is None for p in native_parameters)
    physical_process_norm = float(torch.stack([p.grad.float().norm()
        for p in session.physical_parameters if p.grad is not None]).norm())
    assert physical_process_norm > 0
    session.optimizer.zero_grad(set_to_none=True)
    backward_objectives(generation, process, session.physical_parameters,
                        process_weight=.1, scale=1.)
    for parameter, expected in zip(native_parameters, expected_native):
        torch.testing.assert_close(parameter.grad, expected, atol=0, rtol=0)
    del prepared, prediction, generation, process, task, expected_native
    # A separately labeled fixture header selects an actual batch containing
    # both arms. This is a condition-path test, not training through it.
    batch = next(i for i in range(400)
                 if set(session.arms[i*4:i*4+4]) == {'joint','joint_null'})
    session.completed, session.cursor = batch, batch*4
    observations = []
    prepare = session.model.prepare_content

    def traced(source, text, **kwargs):
        observations.append(dict(caption_present=bool(kwargs['target_request']),
            native_text_is_null=torch.equal(text, session.null_text),
            reasoning_present=any(str(r).strip() for r in source['relations'])))
        return prepare(source, text, **kwargs)

    session.model.prepare_content = traced
    arm_probe = session.step()
    session.model.prepare_content = prepare
    for item, observed in zip(arm_probe['examples'], observations):
        arm = item['condition']
        assert observed == dict(caption_present=arm=='joint', native_text_is_null=arm!='joint',
                                reasoning_present=arm!='joint_null'), (arm, observed)
    assert all(p.grad is None for p in session.model.extractor.foundation.parameters())
    session.model.eval()
    item = data.get(0, 'cpu')
    condition = evidence.input(item)
    outputs = {}
    for mode in ('normal','off','source_mean_values','physical_video_context_off','caption_grounding_off'):
        outputs[mode] = sample(session.model, item['latent'], condition, {'relations':['']},
            item['text'], null, dict(steps=3, shift=5., cfg=5.), video_times=item['times'],
            target_request=item['native_caption'], tokenizer=session.tokenizer, mode=mode)
        assert torch.isfinite(outputs[mode]).all()
    effects = {k:float((v-outputs['normal']).square().mean().sqrt())
               for k,v in outputs.items() if k!='normal'}
    assert all(v > 0 for v in effects.values()), effects
    # Final generation may reuse the just-saved model. Check this against the
    # same parameters restored from disk through the actual production sampler.
    # This is a small real-model computation, not a full-size RGB quality test.
    with tempfile.TemporaryDirectory(prefix='it12_sampler_restore_') as tmp:
        path = Path(tmp)/'actual_small_learned_parameters.pt'
        torch.save(session.model.learned_checkpoint(), path)
        cold = fresh().model
        cold.load_learned_checkpoint(torch.load(path, weights_only=True))
        cold.eval().requires_grad_(False)
        recovered = sample(cold, item['latent'], condition, {'relations':['']},
            item['text'], null, dict(steps=3, shift=5., cfg=5.), video_times=item['times'],
            target_request=item['native_caption'], tokenizer=session.tokenizer, mode='normal')
        torch.testing.assert_close(recovered, outputs['normal'], atol=0, rtol=0)
    report = dict(status='passed_actual_candidate_session', exact_disk_adam_resume=True,
        actual_training_steps_on_first_model=3, condition_fixture_update=batch+1,
        actual_condition_paths=observations, native_caption_partial_condition_exercised=True, phase_counts=[
            {key:session.arms[start:start+800].count(key) for key in ('joint','joint_null')}
            for start in (0,800)], generation_gradients=continuation['gradients'],
        process_gradient_scope='physical_source_and_execution',
        actual_physical_process_gradient_norm=physical_process_norm,
        native_LoRA_gradient_exactly_matches_generation_only=True,
        process_loss=continuation['process'], actual_CFG_controls=effects,
        original_Qwen_frozen=True, actual_sampler_after_disk_reload_exactly_equal=True,
        full_size_checked=False, formal_training_submitted=False,
        candidate_finalized=False, efficacy_proven=False)
    path = ROOT/'experiments/physical_content_r20i12/reports/session_prototype_check.json'
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
