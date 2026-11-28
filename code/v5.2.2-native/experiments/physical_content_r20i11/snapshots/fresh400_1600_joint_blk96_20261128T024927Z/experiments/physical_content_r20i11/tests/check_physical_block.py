"""Actual Wan component checks for the unsubmitted IT11 prototype."""
import copy
import json
import math
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.physical_content_r20i9_2.tests.foundations import cpu_attention, wm
from experiments.physical_content_r20i11.physical_content.physical_block import CooperativePhysicalBlock


def main():
    torch.set_num_threads(2)
    torch.manual_seed(1128111)
    wm.flash_attention = cpu_attention
    native = wm.WanModel(model_type='ti2v', in_dim=48, out_dim=48, dim=64,
        ffn_dim=128, freq_dim=16, text_dim=32, num_heads=4, num_layers=30, text_len=12)
    depths = (0, 7, 14, 21, 28)
    sites = torch.nn.ModuleList([CooperativePhysicalBlock(native.blocks[d], 96) for d in depths])
    state = torch.randn(1, 12, 64)
    modulation = torch.randn(1, 12, 6, 64) * .1
    lengths, grid = torch.tensor([12]), torch.tensor([[3, 2, 2]])
    words, carrier = torch.randn(1, 9, 96), torch.randn(1, 9, 64)
    assert len({s.block.self_attn.v.weight.data_ptr() for s in sites}) == len(depths)
    for depth, site in zip(depths, sites):
        for name, original in native.blocks[depth].named_parameters():
            target = dict(site.block.named_parameters())[name]
            torch.testing.assert_close(target, original, atol=0, rtol=0)
            assert target.data_ptr() != original.data_ptr()
        assert all(not p.requires_grad for p in site.native_reasoning_reference.parameters())
    initial = {}
    for bf16 in (False, True):
        with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
            for site in sites:
                delta = site(state, modulation, lengths, grid, native.freqs, words, carrier)
                assert torch.count_nonzero(delta) == 0
                torch.testing.assert_close(state + delta, state, atol=0, rtol=0)
        initial['bf16' if bf16 else 'fp32'] = True
    optimizer = torch.optim.AdamW(sites.parameters(), lr=1e-4, weight_decay=0.)
    target = torch.randn_like(state)
    gradients = {}
    for step in range(1, 4):
        optimizer.zero_grad(set_to_none=True)
        outputs = [s(state, modulation, lengths, grid, native.freqs, words, carrier) for s in sites]
        sum((state + x - target).square().mean() for x in outputs).backward()
        for index, site in enumerate(sites):
            for name in ('content', 'address'):
                grad = getattr(site, name).weight.grad
                assert grad is not None and torch.isfinite(grad).all() and grad.norm() > 0
                gradients.setdefault(f'{index}.{name}', step)
            for name in ('k', 'v', 'o'):
                grad = getattr(site.block.cross_attn, name).weight.grad
                assert grad is not None and torch.isfinite(grad).all() and grad.norm() > 0
                gradients.setdefault(f'{index}.reasoning_{name}', step)
            assert all(p.grad is None for p in site.native_reasoning_reference.parameters())
            if any(p.grad is not None and p.grad.norm() > 0 for p in site.block.self_attn.parameters()):
                gradients.setdefault(f'{index}.video_attention', step)
        optimizer.step()
    assert all(gradients[f'{i}.video_attention'] == 2 for i in range(len(sites)))
    # Check the optimized difference against complete FFN evaluations, after
    # learning has made it nonzero. It must include the direct text update.
    site = sites[0]
    with torch.no_grad():
        block = site.block
        shift, scale, gate, fs, fc, fg = (block.modulation.unsqueeze(0) + modulation).unbind(2)
        observed = state + block.self_attn(block.norm1(state) * (1 + scale) + shift,
                                         lengths, grid, native.freqs) * gate
        read = site.read_change(observed, words, carrier)
        attention, frozen = block.cross_attn, site.native_reasoning_reference
        heads, width = attention.num_heads, attention.dim // attention.num_heads
        split = lambda value: value.unflatten(-1, (heads, width)).transpose(1, 2)
        query = split(attention.norm_q(attention.q(block.norm3(observed))))
        old_key = split(frozen['norm_k'](frozen['k'](carrier)))
        new_key = split(attention.norm_k(attention.k(carrier + site.address(words))))
        old_value = split(F.linear(carrier, frozen['v'].weight))
        new_value = split(F.linear(carrier + site.content(words), attention.v.weight))
        old_read = ((query @ old_key.transpose(-1, -2) / math.sqrt(width)).softmax(-1)
                    @ old_value).transpose(1, 2).flatten(2)
        new_read = ((query @ new_key.transpose(-1, -2) / math.sqrt(width)).softmax(-1)
                    @ new_value).transpose(1, 2).flatten(2)
        explicit_read = (F.linear(new_read, attention.o.weight)
                         - F.linear(old_read, frozen['o'].weight))
        # The direct FP32 oracle subtracts large readouts, so inspect a full
        # FP64 expression as well rather than treating cancellation as truth.
        rms64 = lambda value, norm: value * torch.rsqrt(
            value.square().mean(-1, keepdim=True) + norm.eps) * norm.weight.double()
        linear64 = lambda value, layer, bias=True: F.linear(value.double(), layer.weight.double(),
            layer.bias.double() if bias and layer.bias is not None else None)
        query64 = split(rms64(linear64(block.norm3(observed), attention.q), attention.norm_q))
        old_key64 = split(rms64(linear64(carrier, frozen['k']), frozen['norm_k']))
        new_key64 = split(rms64(linear64(carrier.double() +
            linear64(words, site.address), attention.k), attention.norm_k))
        old_value64 = split(linear64(carrier, frozen['v'], False))
        new_value64 = split(linear64(carrier.double() +
            linear64(words, site.content), attention.v, False))
        old_read64 = ((query64 @ old_key64.transpose(-1, -2) / math.sqrt(width)).softmax(-1)
                      @ old_value64).transpose(1, 2).flatten(2)
        new_read64 = ((query64 @ new_key64.transpose(-1, -2) / math.sqrt(width)).softmax(-1)
                      @ new_value64).transpose(1, 2).flatten(2)
        reference64 = linear64(new_read64, attention.o, False) - linear64(old_read64, frozen['o'], False)
        stable_error64 = float((read.double() - reference64).abs().max())
        direct_error64 = float((explicit_read.double() - reference64).abs().max())
        torch.testing.assert_close(read, explicit_read, atol=1e-6, rtol=2e-4)
        torch.testing.assert_close(read.double(), reference64, atol=2e-7, rtol=2e-4)
        read_error = float((read - explicit_read).abs().max())
        baseline = block.ffn(block.norm2(observed) * (1 + fc) + fs)
        conditioned = block.ffn(block.norm2(observed + read) * (1 + fc) + fs)
        reference = read + (conditioned - baseline) * fg
        actual = site(state, modulation, lengths, grid, native.freqs, words, carrier)
        torch.testing.assert_close(actual, reference, atol=3e-7, rtol=2e-4)
        response_error = float((actual - reference).abs().max())
        effects = {}
        for mode in site.modes[1:]:
            alternate = site(state, modulation, lengths, grid, native.freqs, words, carrier, mode=mode)
            effects[mode] = float((alternate - actual).square().mean().sqrt())
            assert effects[mode] > 0
        native_only = site(state, modulation, lengths, grid, native.freqs, torch.zeros_like(words), carrier)
        assert native_only.norm() > 0
        zero = site(state, modulation, lengths, grid, native.freqs,
                    torch.zeros_like(words), torch.zeros_like(carrier))
        assert torch.count_nonzero(zero) == 0
        # Equal retrieval addresses and opposite content increments cancel
        # before nonlinear execution; there is no per-word squared correction.
        cancellation = copy.deepcopy(site)
        cancellation.address.weight.zero_()
        pair = torch.randn(1, 1, 96)
        pair = torch.cat((pair, -pair), dim=1)
        duplicate = carrier[:, :1].expand(-1, 2, -1)
        canceled = cancellation.read_change(observed, pair, duplicate)
        without_enhancement = cancellation.read_change(observed, torch.zeros_like(pair), duplicate)
        assert (canceled - without_enhancement).abs().max() < 1e-8
        small = copy.deepcopy(site)
        small.content.weight.mul_(1e-3)
        small.address.weight.mul_(1e-3)
        for name in ('k', 'v', 'o', 'norm_k'):
            original = dict(small.native_reasoning_reference[name].named_parameters())
            for parameter_name, parameter in getattr(small.block.cross_attn, name).named_parameters():
                parameter.copy_(original[parameter_name] +
                                (parameter - original[parameter_name]) * 1e-3)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            value = small(state, modulation, lengths, grid, native.freqs, words, carrier)
        assert torch.isfinite(value).all() and value.norm() > 0 and value.dtype == torch.float32
    report = dict(status='passed_actual_small_Wan_component', initial_zero=initial,
        actual_depth_initialization=list(depths), first_nonzero_gradients=gradients,
        full_trainable_minus_frozen_read_max_error=read_error,
        stable_read_vs_FP64_max_error=stable_error64,
        direct_FP32_read_vs_FP64_max_error=direct_error64,
        full_ffn_difference_max_error=response_error, controls_rms=effects,
        empty_complete_source_zero=True, native_reasoning_value_learns_without_Qwen_increment=True,
        native_reasoning_reference_frozen=True, opposite_content_cancellation=True,
        low_amplitude_bf16_response_survives=True, model_integration_checked=False,
        full_size_checked=False, formal_training_submitted=False, efficacy_proven=False)
    out = Path(__file__).resolve().parents[1] / 'reports/physical_block_prototype_check.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
