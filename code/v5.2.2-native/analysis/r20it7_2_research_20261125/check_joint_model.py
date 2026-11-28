"""Actual small 30-layer Wan + joint task/CFG checks, with synthetic inputs.

These discarded CPU updates do not establish physical quality or PC/SA gains.
No pretrained full-size weights are loaded and no training job is submitted.
"""
import copy
import io
import json
from pathlib import Path
import sys
import types
import warnings

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT)]
package = types.ModuleType('wan')
package.__path__ = ['/home/liuzhirui/model/Wan2.2/wan']
sys.modules['wan'] = package
import wan.modules.model as wan_model
from joint_model import JointRelationWan
from joint_objectives import RelationCodec, joint_task, objective, _haar_axis, spatial_detail_mse
from joint_sampling import sample_joint, relation_noise_for


def cpu_attention(q, k, v, k_lens=None, **kwargs):
    if k_lens is not None and not bool((k_lens == k.shape[1]).all()):
        raise ValueError('CPU check requires complete attention sequences')
    return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                         v.transpose(1, 2)).transpose(1, 2)


def run():
    warnings.filterwarnings('ignore', message='User provided device_type of .cuda., but CUDA is not available.*')
    torch.set_num_threads(2)
    torch.manual_seed(72572)
    wan_model.flash_attention = cpu_attention
    codec = RelationCodec()
    native = wan_model.WanModel(model_type='ti2v', in_dim=48, out_dim=48, dim=24,
        ffn_dim=56, freq_dim=16, text_dim=32, num_heads=3, num_layers=30, text_len=8)
    with torch.no_grad():
        native.head.head.weight.normal_(0, .1)
    model = JointRelationWan(copy.deepcopy(native),
        {'mean': torch.zeros(32), 'scale': torch.tensor(1.)}, len(codec.offsets), source_width=32)
    clean = torch.randn(1, 48, 3, 4, 4)
    video_noise = torch.randn_like(clean)
    rng_state = torch.random.get_rng_state().clone()
    relation_noise = relation_noise_for(video_noise, len(codec.offsets), 42)
    assert torch.equal(rng_state, torch.random.get_rng_state())
    assert torch.equal(relation_noise, relation_noise_for(video_noise, len(codec.offsets), 42))
    support = torch.ones(4, 4)
    support[-1] = 0
    times = torch.tensor([[0., .25, .5]])
    text, null_text = torch.randn(5, 32), torch.randn(1, 32)
    evidence = dict(relations=['Synthetic complete source fixture.'],
        words=torch.randn(6, 32), native_condition=torch.randn(6, 24))
    empty = dict(relations=[''])
    task = joint_task(clean, video_noise, relation_noise, .5, support, codec)
    valid = task.weights > 0
    calls = []
    hooks = [bridge.register_forward_hook(lambda _m, _a, _o, depth=depth: calls.append(depth))
             for depth, bridge in zip(model.sites, model.source_bridges)]
    content = model.prepare_content(evidence, text, video_times=times)
    for handle in hooks:
        handle.remove()
    assert calls == [0, 7, 14, 21, 28]
    assert all(c.shape[1] == 11 for c in content['source_contexts'])
    assert len({b.weight.data_ptr() for b in model.source_bridges}) == 5
    with torch.no_grad():
        no_reasoning = model.prepare_content(empty, text, video_times=times)
        initial_video, initial_relation = model(task.video_noisy, task.relation_noisy, task.sigma,
            no_reasoning, relation_valid=valid)
        official = native([task.video_noisy[0]], torch.full((1, 12), 500.), [text], 12)[0][None]
        torch.testing.assert_close(initial_video, official, rtol=0, atol=0)
        assert initial_relation.abs().max() == 0
        with_reasoning, _ = model(task.video_noisy, task.relation_noisy, task.sigma,
            content, relation_valid=valid)
        initial_condition_change = float((with_reasoning-initial_video).norm())
        assert initial_condition_change > 0  # Never claim joint == native at init.

    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=.005)
    updates = []
    for step in (1, 2):
        optimizer.zero_grad(set_to_none=True)
        content = model.prepare_content(evidence, text, video_times=times)
        pv, pr = model(task.video_noisy, task.relation_noisy, task.sigma, content, relation_valid=valid)
        loss, parts = objective(pv, pr, task, clean, support, codec,
            relation_weight=.1, process_weight=.01)
        loss.backward()
        chosen = ['relation_input.weight', 'relation_head.head.weight', 'clock_input.weight',
            'wan.blocks.0.ffn.0.lora_b', 'wan.blocks.28.self_attn.q.lora_b']
        chosen += [f'source_bridges.{i}.weight' for i in range(5)]
        named = dict(model.named_parameters())
        gradients = {}
        for name in chosen:
            g = named[name].grad
            assert g is not None and bool(torch.isfinite(g).all()), name
            gradients[name] = float(g.norm())
            assert gradients[name] > 0, name
        updates.append(dict(discarded_update=step, total=float(loss.detach()), gradients=gradients))
        optimizer.step()

    # Check both heads and language/LoRA gradients through recomputation.
    other = copy.deepcopy(model)
    other.checkpointing = False
    outputs, gradients = [], []
    for candidate in (model, other):
        candidate.zero_grad(set_to_none=True)
        content = candidate.prepare_content(evidence, text, video_times=times)
        pv, pr = candidate(task.video_noisy, task.relation_noisy, task.sigma,
            content, relation_valid=valid)
        loss, _ = objective(pv, pr, task, clean, support, codec,
            relation_weight=.1, process_weight=.01)
        loss.backward()
        outputs.append((pv.detach(), pr.detach()))
        gradients.append({n: p.grad.detach().clone() for n, p in candidate.named_parameters()
                          if p.requires_grad and p.grad is not None})
    for a, b in zip(*outputs):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert gradients[0].keys() == gradients[1].keys()
    for name in gradients[0]:
        torch.testing.assert_close(gradients[0][name], gradients[1][name], rtol=0, atol=0)

    # Invalid relation slots have no hidden forward channel.
    with torch.no_grad():
        content = model.prepare_content(evidence, text, video_times=times)
        altered = task.relation_noisy.masked_fill(~valid, 123456.)
        a = model(task.video_noisy, task.relation_noisy, task.sigma, content, relation_valid=valid)
        b = model(task.video_noisy, altered, task.sigma, content, relation_valid=valid)
        for x, y in zip(a, b):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
        changed = model(task.video_noisy, -task.relation_noisy, task.sigma, content, relation_valid=valid)
        relation_input_effect = float((a[0]-changed[0]).norm())
        assert relation_input_effect > 0
        donor_qwen = dict(evidence, words=torch.randn_like(evidence['words']))
        c = model(task.video_noisy, task.relation_noisy, task.sigma,
            model.prepare_content(donor_qwen, text, video_times=times), relation_valid=valid)
        qwen_input_effect = float((a[0]-c[0]).norm())
        assert qwen_input_effect > 0

    # Odd borders retain energy; there is no silent dropped edge.
    odd = torch.randn(1, 4, 3, 5, 7, dtype=torch.float64)
    transformed = _haar_axis(_haar_axis(odd, -1), -2)
    torch.testing.assert_close(odd.square().sum(), transformed.square().sum(), rtol=1e-12, atol=1e-12)
    assert bool(torch.isfinite(spatial_detail_mse(odd, torch.ones(5, 7))))
    low_sigma = []
    for s in (0., 1e-7, .1, .5):
        e = (torch.randn_like(clean)*.01).requires_grad_()
        error = codec.output_error(clean, e, torch.tensor(s))
        process = (error.square()*task.weights).sum()/task.weights.sum()
        grad = torch.autograd.grad(process, e)[0]
        assert bool(torch.isfinite(grad).all()) and grad.norm() > 0
        low_sigma.append(dict(sigma=s, gradient_norm=float(grad.norm())))

    policy = dict(steps=3, shift=5., cfg=5.)
    model.eval()
    sample_kwargs = dict(video_times=times, relation_valid=valid)
    sv, sr = sample_joint(model, video_noise, relation_noise, evidence, empty,
        text, null_text, policy, **sample_kwargs)
    assert sv.shape == clean.shape and sr.shape == relation_noise.shape
    assert bool(torch.isfinite(sv).all() and torch.isfinite(sr).all())
    assert sr[~valid].abs().max() == 0
    assert not torch.equal(sr, relation_noise.masked_fill(~valid, 0))
    blob = io.BytesIO()
    torch.save(model.state_dict(), blob)
    blob.seek(0)
    restored = copy.deepcopy(other).eval()
    restored.load_state_dict(torch.load(blob, weights_only=True), strict=True)
    rv, rr = sample_joint(restored, video_noise, relation_noise, evidence, empty,
        text, null_text, policy, **sample_kwargs)
    torch.testing.assert_close(sv, rv, rtol=0, atol=0)
    torch.testing.assert_close(sr, rr, rtol=0, atol=0)
    report = dict(status='small_actual_Wan_joint_path_checked',
        scope='CPU synthetic fixtures and two discarded updates; no full-size or quality claims',
        injection_depths=calls, initial_no_reasoning_native_max_error=float((initial_video-official).abs().max()),
        initial_nonempty_reasoning_change=initial_condition_change,
        private_bridges=True, complete_context_grows_without_truncation=True,
        joint_lora_gradients_from_first_update=True, updates=updates,
        checkpoint_recomputation_outputs_and_gradients_exact=True,
        invalid_relation_slots_cannot_affect_output=True,
        relation_input_effect=relation_input_effect, qwen_input_effect=qwen_input_effect,
        odd_edge_haar_energy_preserved=True, low_sigma_process_gradients=low_sigma,
        joint_sampling_both_states_updated=True, video_rng_unmodified=True,
        restored_sampling_exact=True, relation_channels=len(codec.offsets),
        full_size_mixed_precision_checked=False, reasoning_semantic_benefit_proven=False,
        targets_met=False, formal_training_submitted=False)
    (HERE/'joint_model_checks.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    run()
