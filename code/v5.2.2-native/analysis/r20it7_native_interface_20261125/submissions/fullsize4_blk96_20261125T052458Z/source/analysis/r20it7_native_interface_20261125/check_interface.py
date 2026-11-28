"""Decision-relevant CPU checks on actual small Wan operators; no GPU jobs."""
import copy
import json
from pathlib import Path
import sys
import types

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE)]
package = types.ModuleType('wan')
package.__path__ = ['/home/liuzhirui/model/Wan2.2/wan']
sys.modules['wan'] = package
from wan.modules.model import WanAttentionBlock
from experiments.physical_content_r20i7.physical_content.lora import FrozenBaseLoRALinear
from interface import NativeConditionResponse, probability_difference


def scalar(tensor):
    return float(tensor.detach())


def run():
    torch.manual_seed(72525)
    torch.set_num_threads(2)
    # A source selection can move from negligible to dominant probability.
    # Check that transition, tiny differences and exact equality, including
    # derivatives at neutral initialization (not merely finite forward values).
    l0 = torch.tensor([-180., 0., -1., -2., -100.], requires_grad=True)
    l1 = torch.tensor([0., -180., -1., -2.+1e-6, -100.+1e-3], requires_grad=True)
    unstable = l0.detach().exp()*torch.expm1(l1.detach()-l0.detach())
    assert not bool(torch.isfinite(unstable).all())
    stable = probability_difference(l1, l0)
    expected = (l1.detach().double().exp()-l0.detach().double().exp()).float()
    torch.testing.assert_close(stable, expected, rtol=2e-6, atol=1e-12)
    grad1, grad0 = torch.autograd.grad(stable.sum(), (l1, l0))
    torch.testing.assert_close(grad1, l1.detach().exp(), rtol=2e-6, atol=1e-12)
    torch.testing.assert_close(grad0, -l0.detach().exp(), rtol=2e-6, atol=1e-12)
    assert bool(torch.isfinite(grad1).all() and torch.isfinite(grad0).all())
    block = WanAttentionBlock(dim=24, ffn_dim=56, num_heads=3).requires_grad_(False)
    for index in (0, 2):
        block.ffn[index] = FrozenBaseLoRALinear(block.ffn[index], rank=4, alpha=4)
        with torch.no_grad():
            block.ffn[index].lora_b.normal_(0, .01)
    module = NativeConditionResponse(block, source_width=32)
    query, semantic = torch.randn(1, 6, 24), torch.randn(1, 6, 24)
    n, source = torch.randn(1, 5, 24), torch.randn(1, 5, 32)
    shift, scale, gate = [torch.randn(1, 6, 24) for _ in range(3)]
    visual = block.norm2(semantic) * (1 + scale) + shift
    preactivation = block.ffn[0](visual)
    native_output = semantic + block.ffn[2](block.ffn[1](preactivation)) * gate

    def execute(q=query, h=semantic, words=source, pre=preactivation):
        return module(q, h, n, words, block, shift, scale, gate, preactivation=pre)

    initial = execute()
    torch.testing.assert_close(initial, torch.zeros_like(initial), rtol=0, atol=0)
    torch.testing.assert_close(native_output + initial, native_output, rtol=0, atol=0)

    # A detached reference would introduce spurious query/backbone gradients
    # while the added branch's forward is exactly zero.
    q0, h0 = query.clone().requires_grad_(), semantic.clone().requires_grad_()
    neutral = execute(q=q0, h=h0, pre=None)
    gradient_q, gradient_h = torch.autograd.grad(neutral.sum(), (q0, h0), retain_graph=True)
    assert scalar(gradient_q.abs().max()) == 0
    assert scalar(gradient_h.abs().max()) == 0

    target = torch.randn_like(native_output)
    ((native_output + initial - target).square().mean()).backward()
    first_value = scalar(module.source_update.weight.grad.norm())
    first_lora = scalar(block.ffn[0].lora_b.grad.norm())
    assert first_value > 0 and first_lora > 0
    first_q = scalar(module.q.weight.grad.norm())
    assert first_q == 0  # Expected neutral initialization, not frozen parameters.

    # One source update is sufficient to expose gradients to source content
    # and the separate trainable attention copy. This is not a quality test.
    with torch.no_grad():
        module.source_update.weight.add_(module.source_update.weight.grad, alpha=-.1)
    module.zero_grad(set_to_none=True)
    block.zero_grad(set_to_none=True)
    source2 = source.clone().requires_grad_()
    pre2 = block.ffn[0](visual)
    result2 = execute(words=source2, pre=pre2)
    loss2 = (semantic + block.ffn[2](block.ffn[1](pre2)) * gate + result2 - target).square().mean()
    loss2.backward()
    later = dict(query=scalar(module.q.weight.grad.norm()),
                 key=scalar(module.k.weight.grad.norm()),
                 source=scalar(source2.grad.norm()),
                 ffn_lora=scalar(block.ffn[0].lora_b.grad.norm()))
    assert all(value > 0 for value in later.values())

    # Compare to the literal two-attention formula, including nonzero native
    # biases. The incremental path must never add the O bias a second time.
    with torch.no_grad():
        module.source_update.weight.normal_(0, .05)
        def literal_attention(context):
            q = module._split(module.norm_q(module.q(module.query_norm(query))))
            k = module._split(module.norm_k(module.k(context)))
            p = (q @ k.transpose(-1, -2) / (24 // 3)**.5).softmax(-1)
            v = module._split(block.cross_attn.v(context))
            return block.cross_attn.o((p @ v).transpose(1, 2).flatten(2))
        literal = literal_attention(n + module.source_update(source)) - literal_attention(n)
        read = module.read_delta(query, n, source)
        torch.testing.assert_close(read, literal, rtol=2e-4, atol=2e-7)
        def literal_mean_attention(context):
            q = module._split(module.norm_q(module.q(module.query_norm(query))))
            k = module._split(module.norm_k(module.k(context)))
            p = (q @ k.transpose(-1, -2)/(24//3)**.5).softmax(-1)
            values = block.cross_attn.v(context)
            v = module._split(values.mean(1, keepdim=True).expand_as(values))
            return block.cross_attn.o((p@v).transpose(1, 2).flatten(2))
        mean_literal = literal_mean_attention(n+module.source_update(source))-literal_mean_attention(n)
        mean_read = module.read_delta(query, n, source, mean_values=True)
        torch.testing.assert_close(mean_read, mean_literal, rtol=2e-4, atol=2e-7)
        normalized = block.norm2(semantic + read) * (1 + scale) + shift
        response_literal = (block.ffn(normalized) - block.ffn(visual)) * gate
        response = execute()
        torch.testing.assert_close(response, response_literal, rtol=2e-4, atol=5e-7)

        with torch.autocast('cpu', dtype=torch.bfloat16):
            amp_read = module.read_delta(query, n, source)
            amp_response = execute()
        torch.testing.assert_close(amp_read, read, rtol=0, atol=0)
        torch.testing.assert_close(amp_response, response, rtol=0, atol=0)

        # A concrete counterexample to an overclaim in an earlier draft:
        # a word-constant source increment can still produce nonzero, spatially
        # varied writes even with native anchors and native normalization.
        common = source.mean(1, keepdim=True).expand_as(source)
        common_read = module.read_delta(query, n, common)
        common_response = execute(words=common)
        assert scalar(common_response.square().mean()) > 0
        common_spatial = scalar((common_response-common_response.mean(1, keepdim=True)).square().mean())
        assert common_spatial > 0

        empty_increment = copy.deepcopy(module)
        empty_increment.source_update.weight.zero_()
        with torch.autocast('cpu', dtype=torch.bfloat16):
            amp_pre = block.ffn[0](visual)
            amp_zero = empty_increment(query, semantic, n, source, block, shift,
                                      scale, gate, preactivation=amp_pre)
        assert scalar(amp_zero.abs().max()) == 0

    # Five independent layers must not alias trainable projections or copies.
    blocks = [WanAttentionBlock(dim=24, ffn_dim=56, num_heads=3).requires_grad_(False)
              for _ in range(5)]
    sites = [NativeConditionResponse(b, 32) for b in blocks]
    trainables = [p for site in sites for p in site.parameters() if p.requires_grad]
    assert len(trainables) == len({p.data_ptr() for p in trainables})
    for b, site in zip(blocks, sites):
        for name in ('q', 'k', 'norm_q', 'norm_k'):
            for key, parameter in getattr(site, name).named_parameters():
                torch.testing.assert_close(parameter, dict(getattr(b.cross_attn, name).named_parameters())[key])
                assert parameter.requires_grad

    report = dict(
        status='interface_checks_passed_semantic_sufficiency_not_established',
        scope='CPU actual small Wan operators, synthetic inputs, no trained video or GPU inference',
        original_experiment_modified=False, training_submitted=False,
        initial_native_error=0., zero_source_extra_query_gradient=scalar(gradient_q.abs().max()),
        zero_source_extra_state_gradient=scalar(gradient_h.abs().max()),
        first_value_gradient=first_value, first_lora_gradient=first_lora,
        first_attention_gradient=first_q, later_gradients=later,
        native_attention_formula_error=scalar((read-literal).abs().max()),
        normalized_ffn_formula_error=scalar((response-response_literal).abs().max()),
        source_arithmetic_fp32_under_autocast=True, independent_depth_parameters=True,
        attention_difference_extreme_and_neutral_gradients_passed=True,
        mean_values_control_matches_both_reference_streams=True,
        common_source_response_rms=scalar(common_response.square().mean().sqrt()),
        common_source_spatial_variance=common_spatial,
        semantic_bypass_eliminated=False,
        decision='Native normalization fixes an interface mismatch; anchoring/differencing alone do not eliminate common-content execution. Do not promote this probe to a finalized quality or physics fix.')
    (HERE/'interface_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    run()
