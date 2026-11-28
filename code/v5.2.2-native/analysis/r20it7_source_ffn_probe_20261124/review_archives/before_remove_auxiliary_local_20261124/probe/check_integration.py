"""Actual 30-layer tiny Wan, CPU math attention; no GPU/performance/quality claim."""
import copy
import json
from pathlib import Path
import sys
import types
import warnings

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
wan_namespace = types.ModuleType('wan')
wan_namespace.__path__ = ['/home/liuzhirui/model/Wan2.2/wan']
sys.modules['wan'] = wan_namespace
import wan.modules.model as wan_model
from integration_reference import BackboneReference
from reference import SourceKV, SourceFFNResponse, process_noise_levels, token_noise_levels

torch.manual_seed(1707)
torch.set_num_threads(2)
# Native Wan explicitly selects CUDA autocast; this test runs CPU only.
warnings.filterwarnings('ignore', message='User provided device_type of .cuda., but CUDA is not available.*')


def cpu_attention(q, k, v, k_lens=None, **kwargs):
    if k_lens is not None:
        assert bool((k_lens == k.shape[1]).all()), 'This fixture has no padded video tokens'
    return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                          v.transpose(1, 2)).transpose(1, 2)


wan_model.flash_attention = cpu_attention  # Applies equally to the two CPU comparators.
base = wan_model.WanModel(model_type='ti2v', in_dim=48, out_dim=48, dim=24,
                          ffn_dim=56, freq_dim=16, text_dim=32,
                          num_heads=3, num_layers=30, text_len=8).requires_grad_(False)
with torch.no_grad():
    # The constructor's zero head would make all predictions equal regardless
    # of upstream mistakes. Use a nonzero synthetic head for this logic test.
    base.head.head.weight.normal_(0, .1)
candidate = BackboneReference(copy.deepcopy(base), qwen_width=32)
report = {'scope': '30-layer tiny native Wan, random inputs, CPU math attention',
          'not_tested': ['CUDA attention kernels', 'full-size memory/runtime',
                         'training/scoring pipelines', 'real-video performance'],
          'sites': list(candidate.sites)}

seen_parameters = set()
for depth in candidate.sites:
    physics = candidate.wan.blocks[depth].physical
    assert torch.equal(physics.q.weight, base.blocks[depth].cross_attn.q.weight)
    assert physics.q.weight.requires_grad
    assert not physics.v.weight.requires_grad and not physics.o.weight.requires_grad
    for parameter in physics.parameters():
        assert id(parameter) not in seen_parameters
        seen_parameters.add(id(parameter))
report['matched_depth_initialization_and_independence'] = True

video = torch.randn(1, 48, 3, 4, 4)
caption = torch.randn(5, 32)
qwen, native = torch.randn(1, 4, 32), torch.randn(1, 4, 24)
frame_levels = [torch.full((3,), .5), process_noise_levels(torch.tensor(.7), 3)]
for name, levels in zip(('uniform_noise', 'nonuniform_noise'), frame_levels):
    times = token_noise_levels(levels, 2, 2)[None] * 1000
    original = base([video[0]], times, [caption], 12)[0][None]
    actual = candidate(video, levels, caption, qwen, native)
    assert float(original.abs().max()) > .01
    assert torch.equal(actual, original), (name, float((actual-original).abs().max()))
    assert candidate.executed_sites == [0, 7, 14, 21, 28]
    report[name + '_initial_prediction_max_error'] = float((actual-original).detach().abs().max())

target = torch.randn_like(actual)
(actual-target).square().mean().backward()
first = {str(d): float(candidate.wan.blocks[d].physical.source_shift.weight.grad.norm())
         for d in candidate.sites}
assert all(v > 0 for v in first.values())
with torch.no_grad():
    for depth in candidate.sites:
        weight = candidate.wan.blocks[depth].physical.source_shift.weight
        weight -= .001 * weight.grad
candidate.zero_grad(set_to_none=True)
actual = candidate(video, frame_levels[1], caption, qwen, native)
(actual-target).square().mean().backward()
later = {str(d): {'q': float(candidate.wan.blocks[d].physical.q.weight.grad.norm()),
                  'k': float(candidate.wan.blocks[d].physical.k.weight.grad.norm()),
                  'local_query': float(candidate.wan.blocks[d].physical.local_query.weight.grad.norm())}
         for d in candidate.sites}
assert all(v > 0 for site in later.values() for v in site.values())
memory_grads = {n: float(p.grad.norm()) for n,p in candidate.source_memory.named_parameters()}
assert all(v > 0 for v in memory_grads.values())
report['first_connection_gradients'] = first
report['subsequent_reader_local_gradients'] = later
report['subsequent_qwen_K_V_update_gradients'] = memory_grads

assert all(float(candidate.wan.blocks[d].physical.local.weight.grad.norm()) == 0
           for d in candidate.sites)
with torch.no_grad():
    for parameter in candidate.parameters():
        if parameter.requires_grad and parameter.grad is not None:
            parameter -= .01 * parameter.grad
candidate.zero_grad(set_to_none=True)
actual = candidate(video, frame_levels[1], caption, qwen, native)
(actual-target).square().mean().backward()
local_grads = {str(d): float(candidate.wan.blocks[d].physical.local.weight.grad.norm())
               for d in candidate.sites}
assert all(v > 0 for v in local_grads.values())
report['local_context_contract'] = 'same-frame context changes source queries only'
report['local_gradients_after_query_update'] = local_grads

with torch.no_grad():
    off = candidate(video, frame_levels[1], caption, qwen, native, source_present=False)
    expected_off = base([video[0]], token_noise_levels(frame_levels[1], 2, 2)[None]*1000,
                         [caption], 12)[0][None]
    assert torch.equal(off, expected_off)
    assert candidate.executed_sites == []
    report['source_absent_has_no_stale_physical_execution'] = True

# BF16 arithmetic test at a block: CPU autocast cannot substitute for the
# CUDA-only FP32 time-embedding context in the whole native model forward.
block = copy.deepcopy(base.blocks[7])
physical = SourceFFNResponse(block)
mem = SourceKV(32, 24)
semantic, ffn_input, gate = torch.randn(1, 12, 24), torch.randn(1, 12, 24), torch.randn(1, 12, 24)
with torch.autocast('cpu', dtype=torch.bfloat16):
    zero = physical(semantic, ffn_input, mem(qwen, native), block.ffn, gate, (3, 2, 2))
assert bool(torch.isfinite(zero).all()) and int(torch.count_nonzero(zero)) == 0
with torch.no_grad():
    physical.source_shift.weight.normal_(0, .01)
with torch.autocast('cpu', dtype=torch.bfloat16):
    response = physical(semantic, ffn_input, mem(qwen, native), block.ffn, gate, (3, 2, 2))
    loss = response.float().square().mean()
loss.backward()
assert bool(torch.isfinite(response).all()) and float(response.detach().abs().max()) > 0
assert all(bool(torch.isfinite(p.grad).all()) for p in physical.parameters() if p.grad is not None)
assert float(mem.value_update.weight.grad.norm()) > 0
report['cpu_bf16_response'] = {'zero_initialization': True, 'finite_output_and_gradients': True,
                             'value_update_gradient': float(mem.value_update.weight.grad.norm()),
                             'not_a_CUDA_autocast_test': True}

path = Path(__file__).with_name('integration_review.json')
path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
print(json.dumps({'report': str(path), 'sites': report['sites'],
                  'initial_max_error': report['uniform_noise_initial_prediction_max_error'],
                  'bf16': report['cpu_bf16_response']}, ensure_ascii=False))
