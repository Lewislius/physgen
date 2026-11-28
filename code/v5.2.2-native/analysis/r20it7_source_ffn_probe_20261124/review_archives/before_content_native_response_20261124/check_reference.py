"""CPU checks of a candidate's algebra/interfaces, not evidence of video quality."""
import copy
import json
from pathlib import Path
import sys
import types

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reference import SourceKV, SourceFFNResponse, process_noise_levels, token_noise_levels

torch.set_num_threads(2)
torch.manual_seed(1705)
wan = types.ModuleType('wan')
wan.__path__ = ['/home/liuzhirui/model/Wan2.2/wan']
sys.modules['wan'] = wan
from wan.modules.model import WanAttentionBlock

block = WanAttentionBlock(dim=24, ffn_dim=56, num_heads=3,
                          cross_attn_norm=True).requires_grad_(False)
memory = SourceKV(32, 24)
executor = SourceFFNResponse(block, query_chunk=3, source_chunk=2)
semantic, ffn_input = torch.randn(1, 7, 24), torch.randn(1, 7, 24)
qwen, native = torch.randn(1, 5, 32), torch.randn(1, 5, 24)
gate, target = torch.randn(1, 7, 24), torch.randn(1, 7, 24)
grid = (1, 1, 7)
base = block.ffn(ffn_input) * gate
report = {'scope': 'Small CPU Wan block, random tensors, no video training or evaluation',
          'source_query_contract': 'native post-text state; no auxiliary neighborhood module',
          'production_geometry': {'width': 3072, 'ffn_width': 14336, 'heads': 24},
          'status': 'candidate; not integrated or submitted'}

delta = executor(semantic, ffn_input, memory(qwen, native), block.ffn, gate, grid)
assert torch.equal(base + delta, base), ('zero-init delta', float(delta.detach().abs().max()),
                                        'finite', bool(torch.isfinite(delta).all()))
assert bool(block.ffn[2].bias.abs().sum() > 0)
assert all(p.requires_grad for n,p in executor.named_parameters()
           if not n.startswith(('v.', 'o.')))
assert not any(p.requires_grad for layer in (executor.v,executor.o) for p in layer.parameters())
assert not any(p.requires_grad for p in block.parameters())
report['zero_initialization'] = {'maximum_delta': float(delta.detach().abs().max()),
                                 'native_nonzero_output_bias_counted_once': True}

(base + delta - target).square().mean().backward()
first_grad = float(executor.source_shift.weight.grad.norm())
assert first_grad > 0
report['initial_source_shift_gradient'] = first_grad
report['initialization_contract'] = ('At exactly zero source_shift only that connection opens; '
    'reader and source K/V updates receive gradients after it becomes nonzero.')
with torch.no_grad():
    executor.source_shift.weight -= 0.1 * executor.source_shift.weight.grad
executor.zero_grad(set_to_none=True)
memory.zero_grad(set_to_none=True)

delta = executor(semantic, ffn_input, memory(qwen, native), block.ffn, gate, grid)
(base + delta - target).square().mean().backward()
grads = {name: float(param.grad.norm()) if param.grad is not None else 0.
         for name, param in list(executor.named_parameters())
         + [('memory.' + n, p) for n, p in memory.named_parameters()]}
for name in ('q.weight', 'k.weight',
             'memory.key_update.weight', 'memory.value_update.weight'):
    assert grads[name] > 0, name
report['gradients_after_connection_opens'] = grads

# Check the production-relevant memory-saving path against the ordinary graph.
plain = copy.deepcopy(executor)
plain.checkpointing = False
plain_memory = copy.deepcopy(memory)
plain.zero_grad(set_to_none=True)
plain_memory.zero_grad(set_to_none=True)
plain_delta = plain(semantic, ffn_input, plain_memory(qwen, native), block.ffn, gate, grid)
(base + plain_delta - target).square().mean().backward()
gradient_difference = max(float((p.grad - dict(plain.named_parameters())[n].grad).abs().max())
                          for n,p in executor.named_parameters() if p.requires_grad and p.grad is not None)
assert gradient_difference < 2e-6
report['checkpoint_gradient_max_error'] = gradient_difference

with torch.no_grad():
    mem = memory(qwen, native)
    logp, values = executor.read(semantic, mem)
    basis = executor.source_basis(values)
    linear_source_sum = torch.einsum('bhqs,bshf->bqf', logp.exp(), basis)
    read = torch.einsum('bhqs,bshd->bqhd', logp.exp(), values).flatten(-2)
    linear_native = executor.source_shift(executor.o(read))
    assert torch.allclose(linear_source_sum, linear_native, atol=2e-6, rtol=2e-5)
    report['multihead_value_correspondence_max_error'] = float((linear_source_sum-linear_native).abs().max())
    expected = executor(semantic, ffn_input, mem, block.ffn, gate, grid)
    perm = torch.tensor([2, 4, 1, 0, 3])
    paired_perm = executor(semantic, ffn_input, (mem[0][:, perm], mem[1][:, perm]), block.ffn, gate, grid)
    assert torch.allclose(expected, paired_perm, atol=2e-6, rtol=2e-5)
    executor.query_chunk, executor.source_chunk = 7, 5
    whole = executor(semantic, ffn_input, mem, block.ffn, gate, grid)
    assert torch.allclose(expected, whole, atol=2e-6, rtol=2e-5)
    report['query_source_tiling_max_error'] = float((expected-whole).abs().max())

# Explicit review counterexample: source-wise nonlinearity is not enough to
# identify correct reasoning. Modulation removes the condition-only response
# when native activation is zero; it does not remove all generic corrections.
b = torch.tensor(0.)
shifts = torch.tensor([-1., 1.])
additive = (F.gelu(b + shifts, approximate='tanh') - F.gelu(b, approximate='tanh')).mean()
modulated_zero = (F.gelu(b * (1+shifts), approximate='tanh') - F.gelu(b, approximate='tanh')).mean()
b = torch.tensor(.5)
separate = (F.gelu(b * (1+shifts), approximate='tanh') - F.gelu(b, approximate='tanh')).mean()
pooled = F.gelu(b * (1+shifts.mean()), approximate='tanh') - F.gelu(b, approximate='tanh')
assert float(modulated_zero) == 0 and float(additive) > .1
assert abs(float(separate-pooled)) > .01
report['nonlinear_source_review'] = {
    'discarded_additive_at_zero_native_activation': float(additive),
    'adopted_modulation_at_zero_native_activation': float(modulated_zero),
    'separate_response': float(separate), 'pooled_response': float(pooled),
    'limitation': 'At nonzero native activation, source fusion can still respond to source variance. '
                  'It does not by itself eliminate a generic correction or prove semantic use.'}

clean, noise = torch.randn(1, 48, 5, 3, 4), torch.randn(1, 48, 5, 3, 4)
levels = process_noise_levels(torch.tensor(.7), 5)
sigma = levels[None, None, :, None, None]
noisy = (1-sigma)*clean + sigma*noise
recovered = noisy - sigma*(noise-clean)
assert torch.allclose(recovered, clean, atol=5e-7)
tokens = token_noise_levels(levels, 3, 4).reshape(5, 3, 4)
assert torch.equal(tokens, levels[:, None, None].expand(5, 3, 4))
report['per_frame_noise_contract'] = {'levels': levels.tolist(),
    'reconstruction_max_error': float((recovered-clean).abs().max()),
    'target': 'epsilon - clean, per local noise coordinate',
    'old_scalar_sigma_process_KL': 'not applied to this candidate task'}

report['unproven'] = ['real-video benefit of source-specific execution',
    'common correction and source-variance bias after training',
    'nonuniform-noise training benefit with uniform-noise inference',
    'full-size memory/runtime and complete backbone integration',
    'PC/SA/Joint and appearance improvements']
path = Path(__file__).with_name('algebra_review.json')
path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
print(json.dumps({'report': str(path), 'zero_delta': report['zero_initialization']['maximum_delta'],
                  'first_gradient': first_grad,
                  'source_variance_counterexample': report['nonlinear_source_review']}, ensure_ascii=False))
