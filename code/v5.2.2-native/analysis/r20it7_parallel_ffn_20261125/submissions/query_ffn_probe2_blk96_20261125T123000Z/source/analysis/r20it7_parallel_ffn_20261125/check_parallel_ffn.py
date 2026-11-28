"""Actual small Wan source/expert learning checks; not video-quality evidence."""
import json
from pathlib import Path
import sys
import types
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
wan = types.ModuleType('wan')
wan.__path__ = ['/home/liuzhirui/model/Wan2.2/wan']
sys.modules['wan'] = wan
from wan.modules.model import WanAttentionBlock
from parallel_ffn import ParallelPhysicalFFN, native_and_physical_ffn
from source_word_interaction import SourceWordInteraction


def run():
    torch.set_num_threads(2)
    torch.manual_seed(1125)
    native = WanAttentionBlock(dim=24, ffn_dim=56, num_heads=3).requires_grad_(False)
    original = {n: p.detach().clone() for n, p in native.named_parameters()}
    experts = [ParallelPhysicalFFN(native) for _ in range(5)]
    readers = [SourceWordInteraction(native, 32) for _ in range(5)]
    original_ptr = {p.data_ptr() for p in native.parameters()}
    learned = [p for m in experts+readers for p in m.parameters() if p.requires_grad]
    assert len(learned) == len({p.data_ptr() for p in learned})
    assert all(p.data_ptr() not in original_ptr for p in learned)
    expert, reader = experts[0], readers[0]
    torch.testing.assert_close(expert.up.weight, native.ffn[0].weight)
    torch.testing.assert_close(expert.down.weight, native.ffn[2].weight)
    assert expert.up.weight.requires_grad and expert.down.weight.requires_grad
    h, words, native_words = torch.randn(1, 9, 24), torch.randn(1, 7, 32), torch.randn(1, 7, 24)
    shift, scale, gate = [torch.randn(1, 1, 24) for _ in range(3)]
    read = reader(h, words, native_words)
    result, base, delta = native_and_physical_ffn(native, expert, h, read, shift, scale, gate)
    torch.testing.assert_close(delta, torch.zeros_like(delta), atol=0, rtol=0)
    torch.testing.assert_close(result, base, atol=0, rtol=0)
    target = torch.randn_like(result)
    (result-target).square().mean().backward()
    first = float(reader.content.weight.grad.norm())
    assert first > 0
    with torch.no_grad():
        reader.content.weight.add_(reader.content.weight.grad, alpha=-0.1)
    expert.zero_grad(set_to_none=True)
    reader.zero_grad(set_to_none=True)
    words2 = words.detach().clone().requires_grad_(True)
    read = reader(h, words2, native_words)
    result, base2, delta = native_and_physical_ffn(native, expert, h, read, shift, scale, gate)
    (result-target).square().mean().backward()
    later = dict(up=float(expert.up.weight.grad.norm()), down=float(expert.down.weight.grad.norm()),
                 qwen_words=float(words2.grad.norm()), query=float(reader.q.weight.grad.norm()),
                 key=float(reader.k.weight.grad.norm()), content=float(reader.content.weight.grad.norm()))
    assert all(v > 0 for v in later.values())
    with torch.no_grad():
        for p in expert.parameters():
            if p.grad is not None:
                p.add_(p.grad, alpha=-0.1)
    for name, p in native.named_parameters():
        torch.testing.assert_close(p, original[name], atol=0, rtol=0)
    torch.testing.assert_close(base2, base, atol=0, rtol=0)
    expert.zero_grad(set_to_none=True)
    h0 = h.detach().clone().requires_grad_(True)
    zero = expert(h0, torch.zeros_like(read), shift, scale, gate)
    assert float(zero.detach().abs().max()) == 0
    zero.sum().backward()
    assert all(float(p.grad.abs().max()) == 0 for p in expert.parameters() if p.grad is not None)
    assert float(h0.grad.abs().max()) == 0
    with torch.no_grad():
        read = reader(h, words, native_words)
        u0, u1 = expert.norm(h)*(1+scale)+shift, expert.norm(h+read)*(1+scale)+shift
        literal = (expert.down(expert.activation(expert.up(u1)))
                   - expert.down(expert.activation(expert.up(u0))))*gate
        actual = expert(h, read, shift, scale, gate)
        error = float((literal-actual).abs().max())
        torch.testing.assert_close(actual, literal, rtol=3e-4, atol=4e-7)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            amp = expert(h, reader(h, words, native_words), shift, scale, gate)
        torch.testing.assert_close(amp, actual, atol=0, rtol=0)
        common_words = words.mean(1, keepdim=True).expand_as(words)
        old_var = float(reader.content(common_words).var(1, unbiased=False).mean())
        new_var = float(reader.execution_values(common_words, native_words).var(1, unbiased=False).mean())
        assert old_var == 0 and new_var > 0
        assert float(reader.execution_values(words, torch.zeros_like(native_words)).abs().max()) == 0
        assert float(reader.execution_values(torch.zeros_like(words), native_words).abs().max()) == 0
        common_read = read.mean(1, keepdim=True).expand_as(read)
        common_rms = float(expert(h, common_read, shift, scale, gate).square().mean().sqrt())
        assert common_rms > 0  # Never claim double FFNs eliminate every shortcut.
        native_ffn = native.ffn(u0)
        physical_ffn = expert.down(expert.activation(expert.up(u0))) + native.ffn[2].bias
        wrong_reference_rms = float((physical_ffn-native_ffn).square().mean().sqrt())
        assert wrong_reference_rms > 0
    report = dict(status='source_interaction_and_parallel_expert_prototype_checked',
        scope='Small actual Wan FFN, synthetic inputs, two discarded gradient steps; no full-size video training',
        native_input_and_parameters_unchanged=True, independent_trainable_experts=True,
        initial_native_error=0., source_empty_response_and_extra_gradients=0.,
        first_qwen_value_gradient=first, second_step_gradients=later,
        literal_difference_max_error=error, fp32_under_autocast=True,
        common_qwen_old_value_word_variance=old_var, common_qwen_new_value_word_variance=new_var,
        wrong_native_reference_generic_response_rms=wrong_reference_rms,
        common_read_can_still_generate_response_rms=common_rms,
        all_common_reasoning_shortcuts_solved=False, quality_or_PC_SA_gain_proven=False, training_submitted=False)
    (HERE/'operator_report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    run()
