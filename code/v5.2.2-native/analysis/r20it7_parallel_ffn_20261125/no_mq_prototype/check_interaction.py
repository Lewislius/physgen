"""Check important execution contracts; not a generated-video evaluation."""
import copy
import json
from pathlib import Path
import sys
import types
import warnings

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
wan = types.ModuleType('wan')
wan.__path__ = ['/home/liuzhirui/model/Wan2.2/wan']
sys.modules['wan'] = wan
from wan.modules.model import WanModel
from content_interaction import NativeContentInteraction, ReasoningExecutionValues


def main():
    warnings.filterwarnings('ignore', message='User provided device_type of .cuda., but CUDA is not available.*')
    torch.set_num_threads(2)
    torch.manual_seed(112538)
    native = WanModel(model_type='ti2v', in_dim=48, out_dim=48, dim=24,
                      ffn_dim=56, freq_dim=16, text_dim=32, num_heads=3,
                      num_layers=1, text_len=8).blocks[0].requires_grad_(False)
    original = {key: value.clone() for key, value in native.state_dict().items()}
    operator = NativeContentInteraction(native)
    source = ReasoningExecutionValues(native, source_width=32)
    assert operator.up.weight.data_ptr() != native.ffn[0].weight.data_ptr()
    assert operator.modulation.weight.data_ptr() != operator.up.weight.data_ptr()
    assert operator.down.weight.data_ptr() != native.ffn[2].weight.data_ptr()
    assert all(p.requires_grad for p in operator.parameters())
    torch.testing.assert_close(operator.up.weight, native.ffn[0].weight, atol=0, rtol=0)
    torch.testing.assert_close(operator.modulation.weight, native.ffn[0].weight, atol=0, rtol=0)
    torch.testing.assert_close(operator.down.weight, native.ffn[2].weight, atol=0, rtol=0)
    assert operator.modulation.bias is None and operator.down.bias is None
    assert source.content.bias is None and source.native_v.bias is None and source.native_o.bias is None

    batch, frames, spatial, words, width, heads = 1, 2, 3, 7, 24, 3
    h = torch.randn(batch, frames*spatial, width)
    shift, scale, gate = [torch.randn(batch, 1, width)*.2 for _ in range(3)]
    gate = gate+.7
    reasoning = torch.randn(batch, frames, words, 32)
    native_words = torch.randn(batch, words, width)
    probability = torch.randn(batch, frames, heads, spatial, words).softmax(-1)
    read = source.read(probability, reasoning, native_words).flatten(1, 2)
    initial = operator(h, read, shift, scale, gate)
    assert torch.count_nonzero(initial) == 0
    # Counterexample to the external draft: adding native values as a base
    # makes the otherwise-zero Qwen interface non-neutral.
    native_base = source.native_v(native_words)[:, None].expand(batch, frames, words, width)
    split = native_base.unflatten(-1, (heads, width//heads)).transpose(2, 3)
    unanchored_read = source.native_o((probability @ split).transpose(2, 3).flatten(-2)).flatten(1, 2)
    bad_delta = operator(h, unanchored_read, shift, scale, gate)
    assert torch.count_nonzero(bad_delta) > 0

    native_input = native.norm2(h).float()*(1+scale)+shift
    native_out = h+native.ffn(native_input).float()*gate
    target = torch.randn_like(native_out)
    parameters = list(operator.parameters())+[source.content.weight]
    optimizer = torch.optim.SGD(parameters, lr=.05)
    gradients = []
    for update in (1, 2):
        optimizer.zero_grad(set_to_none=True)
        m = source.read(probability, reasoning, native_words).flatten(1, 2)
        delta = operator(h, m, shift, scale, gate)
        loss = (native_out+delta-target).square().mean()
        loss.backward()
        row = dict(update=update, content=float(source.content.weight.grad.norm()),
                   up=float(operator.up.weight.grad.norm()),
                   modulation=float(operator.modulation.weight.grad.norm()),
                   down=float(operator.down.weight.grad.norm()))
        assert row['content'] > 0
        if update == 2:
            assert all(row[name] > 0 for name in ('up', 'modulation', 'down'))
        optimizer.step()
        gradients.append(row)

    # Compare the stable implementation with the literal mathematical
    # response and its parameter/input derivatives after the weights update.
    m = torch.randn_like(h, requires_grad=True)
    actual = operator(h, m, shift, scale, gate)
    zero = h.new_zeros(batch, 1, width)
    a = operator.activation(operator.up(operator.norm(h)*(1+scale)+shift))
    a0 = operator.activation(operator.up(operator.norm(zero)*(1+scale)+shift))
    expected = operator.down((a-a0)*operator.modulation(m))*gate
    torch.testing.assert_close(actual, expected, atol=2e-7, rtol=2e-5)
    selected = [m, operator.up.weight, operator.modulation.weight, operator.down.weight]
    g1 = torch.autograd.grad(actual.square().mean(), selected, retain_graph=True)
    g2 = torch.autograd.grad(expected.square().mean(), selected)
    for left, right in zip(g1, g2):
        torch.testing.assert_close(left, right, atol=3e-8, rtol=2e-4)

    with torch.no_grad():
        for p in operator.parameters():
            p.add_(torch.randn_like(p)*.02)
        zero_content = operator(h, torch.zeros_like(h), shift, scale, gate)
        zero_state = operator(torch.zeros_like(h), m, shift, scale, gate)
        assert torch.count_nonzero(zero_content) == 0
        torch.testing.assert_close(zero_state, torch.zeros_like(zero_state), atol=1e-7, rtol=0)
        m2 = torch.randn_like(m)
        combined = operator(h, m+m2, shift, scale, gate)
        separate = operator(h, m, shift, scale, gate)+operator(h, m2, shift, scale, gate)
        torch.testing.assert_close(combined, separate, atol=2e-7, rtol=2e-5)
        empty_read = source.read(torch.empty(batch, frames, heads, spatial, 0),
                                 reasoning[:, :, :0], native_words[:, :0])
        assert torch.count_nonzero(empty_read) == 0
        with torch.autocast('cpu', dtype=torch.bfloat16):
            mixed_precision = operator(h, m, shift, scale, gate)
        assert mixed_precision.dtype == torch.float32
        torch.testing.assert_close(mixed_precision, operator(h, m, shift, scale, gate), atol=0, rtol=0)
        for key, value in native.state_dict().items():
            torch.testing.assert_close(value, original[key], atol=0, rtol=0)

    result = dict(status='passed', scope='operator algebra, precision and first/second-update gradients',
                  actual_Wan_modules=True, production_dimensions_from_native_block=True,
                  native_parameters_unchanged=True, copied_parameters_trainable_and_independent=True,
                  neutral_content_initialization=True, zero_source_after_parameter_drift=True,
                  zero_state_after_parameter_drift=True, literal_formula_and_gradients_match=True,
                  content_linearity_at_fixed_state=True, autocast_keeps_float32_execution=True,
                  old_native_value_base_is_non_neutral=True, gradients=gradients,
                  full_Wan_generation_verified=False, video_quality_verified=False,
                  formal_training_submitted=False)
    (HERE/'interaction_report.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
