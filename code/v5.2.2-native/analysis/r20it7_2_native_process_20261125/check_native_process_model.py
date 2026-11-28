"""Actual small Wan implementation checks; no benchmark or quality claim."""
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
sys.path.insert(0, str(ROOT))
package = types.ModuleType('wan')
package.__path__ = ['/home/liuzhirui/model/Wan2.2/wan']
sys.modules['wan'] = package
import wan.modules.model as wan_model
from analysis.r20it7_2_native_process_20261125.native_process_model import NativeProcessWan, loss
from experiments.physical_content_r20i7.physical_content.objectives import flow_task


def cpu_attention(q, k, v, k_lens=None, **kwargs):
    if k_lens is not None and not bool((k_lens == k.shape[1]).all()):
        raise ValueError('This CPU fixture uses complete attention sequences')
    return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                         v.transpose(1, 2)).transpose(1, 2)


def main():
    warnings.filterwarnings('ignore', message='User provided device_type of .cuda., but CUDA is not available.*')
    torch.set_num_threads(2)
    torch.manual_seed(11727)
    wan_model.flash_attention = cpu_attention
    native = wan_model.WanModel(model_type='ti2v', in_dim=48, out_dim=48, dim=24,
        ffn_dim=56, freq_dim=16, text_dim=32, num_heads=3, num_layers=30, text_len=8)
    with torch.no_grad():
        native.head.head.weight.normal_(0, .1)
    model = NativeProcessWan(copy.deepcopy(native),
        {'mean': torch.zeros(32), 'scale': torch.tensor(1.)}, source_width=32, rank=4)
    clean = torch.randn(1, 48, 5, 4, 4)
    task = flow_task(clean, torch.randn_like(clean), .5)
    valid, times = torch.ones(4, 4), torch.tensor([[0., .2, .4, .6, .8]])
    text = torch.randn(5, 32)
    evidence = dict(relations=['Complete reasoning test fixture.'],
                    words=torch.randn(6, 32), native_condition=torch.randn(6, 24))
    empty = dict(relations=[''])
    initial = model.prepare_content(empty, text, video_times=times)
    with torch.no_grad():
        actual = model(task.noisy, .5, initial)
        expected = native([task.noisy[0]], torch.full((1, 20), 500.), [text], 20)[0][None]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        full = model.prepare_content(evidence, text, video_times=times)
        change = (model(task.noisy, .5, full)-actual).norm().item()
        assert change > 0  # Do not claim caption+reasoning initial equality.
    assert len(model.lora_targets) == 300
    assert len({b.weight.data_ptr() for b in model.source_bridges}) == 5
    assert all(c.shape == (1, 11, 24) for c in full['contexts'])
    named = dict(model.named_parameters())
    for depth in range(30):
        assert not named[f'wan.blocks.{depth}.cross_attn.v.base.weight'].requires_grad
        assert named[f'wan.blocks.{depth}.cross_attn.v.lora_b'].requires_grad
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=.005)
    updates = []
    for step in (1, 2):
        optimizer.zero_grad(set_to_none=True)
        content = model.prepare_content(evidence, text, video_times=times)
        prediction = model(task.noisy, .5, content)
        total, terms = loss(prediction, task, clean, valid, times,
                            process_generator=torch.Generator().manual_seed(42))
        total.backward()
        selected = [f'source_bridges.{i}.weight' for i in range(5)]
        selected += [f'wan.blocks.{d}.cross_attn.{part}' for d in model.sites
                     for part in ('clock_query.weight', 'q.lora_b', 'k.lora_b', 'v.lora_b', 'o.lora_b')]
        selected += ['wan.blocks.0.self_attn.q.lora_b', 'wan.blocks.28.ffn.0.lora_b']
        gradients = {}
        for name in selected:
            grad = named[name].grad
            assert grad is not None and torch.isfinite(grad).all() and grad.norm() > 0, name
            gradients[name] = grad.norm().item()
        updates.append(dict(step=step, total=total.item(), process=terms['process'].item(), gradients=gradients))
        optimizer.step()
    # Actual depth mapping, full source context, and unchanged clock in controls.
    received = []
    handles = [block.cross_attn.register_forward_pre_hook(
        lambda _m, args, d=d: received.append((d, isinstance(args[1], tuple),
            args[1][0].shape[1] if isinstance(args[1], tuple) else args[1].shape[1])))
        for d, block in enumerate(model.wan.blocks)]
    normal = model.prepare_content(evidence, text, video_times=times)
    no_source = model.prepare_content(evidence, text, video_times=times, mode='reasoning_off')
    torch.testing.assert_close(normal['clock'], no_source['clock'], rtol=0, atol=0)
    with torch.no_grad():
        normal_output = model(task.noisy, .5, normal)
    for handle in handles:
        handle.remove()
    assert [d for d, has_clock, length in received if length == 11 and has_clock] == list(model.sites)
    assert all(length == 8 for d, _, length in received if d not in model.sites)
    # Checkpoint recomputation must preserve new nested context and gradients.
    other = copy.deepcopy(model)
    other.checkpointing = False
    outputs, gradients = [], []
    for candidate in (model, other):
        candidate.zero_grad(set_to_none=True)
        content = candidate.prepare_content(evidence, text, video_times=times)
        prediction = candidate(task.noisy, .5, content)
        total, _ = loss(prediction, task, clean, valid, times,
                         process_generator=torch.Generator().manual_seed(42))
        total.backward()
        outputs.append(prediction.detach())
        gradients.append({n: p.grad.detach().clone() for n, p in candidate.named_parameters()
                          if p.requires_grad and p.grad is not None})
    torch.testing.assert_close(*outputs, rtol=0, atol=0)
    assert gradients[0].keys() == gradients[1].keys()
    for name in gradients[0]:
        torch.testing.assert_close(gradients[0][name], gradients[1][name], rtol=0, atol=0)
    blob = io.BytesIO()
    torch.save(model.state_dict(), blob)
    blob.seek(0)
    other.load_state_dict(torch.load(blob, weights_only=True), strict=True)
    with torch.no_grad():
        restored = other(task.noisy, .5, other.prepare_content(evidence, text, video_times=times))
        torch.testing.assert_close(restored, normal_output, rtol=0, atol=0)
    report = dict(status='research_path_implemented_not_released',
        initial_caption_only_native_max_error=(actual-expected).abs().max().item(),
        initial_nonempty_reasoning_changes_prediction=change,
        source_depths=list(model.sites), lora_targets=len(model.lora_targets),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        independent_content_bridges=True, native_cross_attention_adapts=True,
        no_auxiliary_process_head_or_state=True, clock_preserved_in_reasoning_control=True,
        checkpointed_forward_backward_equal=True, checkpoint_roundtrip_equal=True,
        updates=updates, scope='Actual small Wan on CPU with two discarded updates; no physical quality evidence',
        formal_training_submitted=False, quality_targets_met=False)
    (HERE/'native_process_model_checks.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k != 'updates'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
