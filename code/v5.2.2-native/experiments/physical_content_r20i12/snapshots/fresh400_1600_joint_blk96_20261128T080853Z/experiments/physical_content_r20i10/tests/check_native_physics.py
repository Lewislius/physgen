"""Check actual native-block integration, not physical efficacy or quality."""
import copy
import json
from pathlib import Path
import sys
import warnings

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.physical_content_r20i9_2.tests.foundations import foundation, cpu_attention, wm
from experiments.physical_content_r20i10.physical_content.native_physics import JointPhysicalSite
from experiments.physical_content_r20i10.physical_content.source import (
    CompleteReasoningEnhancement, ReasoningTokenizer)


def main():
    warnings.filterwarnings('ignore', message='User provided device_type of .cuda., but CUDA is not available.*')
    torch.set_num_threads(2)
    torch.manual_seed(1127103)
    wm.flash_attention = cpu_attention
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        '/home/liuzhirui/model/Qwen3-VL/Qwen3-VL-8B-Instruct', local_files_only=True)
    qwen = foundation(vocab_size=max(tokenizer.get_vocab().values()) + 1)
    encoder = CompleteReasoningEnhancement(qwen, tokenizer.chat_template)
    tokenize = ReasoningTokenizer(tokenizer, 'cpu')
    reasoning = dict(relations=['An applied load bends the flexible rod.',
        'Within its elastic range, the rod recovers when the load is removed.'])
    tokens = tokenize(reasoning)
    changed_tokens = tokenize(dict(relations=[
        'The rigid brittle rod breaks after an excessive load.',
        'The separated pieces cannot recover their original intact shape.']))
    words = encoder(tokens)
    assert words.shape == (1, len('\n'.join(reasoning['relations']).split()), 256)
    assert all(not p.requires_grad and p.grad is None for p in qwen.parameters())
    assert all(p.requires_grad for p in encoder.enhancement.parameters())
    native = wm.WanModel(model_type='ti2v', in_dim=48, out_dim=48, dim=64,
        ffn_dim=128, freq_dim=16, text_dim=32, num_heads=4, num_layers=30, text_len=12)
    depths = (0, 7, 14, 21, 28)
    sites = torch.nn.ModuleList([JointPhysicalSite(native.blocks[d], 256) for d in depths])
    state = torch.randn(1, 12, 64)
    modulation = torch.randn(1, 12, 6, 64) * .1
    grid, lengths = torch.tensor([[3, 2, 2]]), torch.tensor([12])
    context = torch.randn(1, 12, 64)
    native_words = torch.randn(1, words.shape[1], 64)
    # Check five actual depth copies, without silently replacing every source
    # projection by layer zero or sharing a trained tensor between depths.
    for depth, site in zip(depths, sites):
        for name in ('q', 'k', 'v', 'o'):
            torch.testing.assert_close(getattr(site.reader, name).weight,
                getattr(native.blocks[depth].cross_attn, name).weight, atol=0, rtol=0)
    assert len({s.reader.content.weight.data_ptr() for s in sites}) == len(depths)
    equalities = {}
    for dtype in (torch.float32, torch.bfloat16):
        with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16,
                                            enabled=dtype == torch.bfloat16, cache_enabled=False):
            for depth, site in zip(depths, sites):
                block = native.blocks[depth]
                reference = block(state, modulation, lengths, grid, native.freqs, context, None)
                actual = site(block, state, modulation, lengths, grid, native.freqs,
                              context, words, native_words)
                torch.testing.assert_close(actual, reference, atol=0, rtol=0)
        equalities[str(dtype)] = True
    # One native block is executed, rather than a conditional and reference
    # block pair. Check real call counts through the exact production site.
    calls = {'q': 0, 'k': 0, 'v': 0, 'o': 0, 'up': 0, 'down': 0, 'caption': 0}
    handles = []
    block, site = native.blocks[0], sites[0]
    for name in ('q', 'k', 'v', 'o'):
        def hit(module, args, output, name=name): calls[name] += 1
        handles.append(getattr(block.self_attn, name).register_forward_hook(hit))
    for name, module in [('up', block.ffn[0]), ('down', block.ffn[2]), ('caption', block.cross_attn)]:
        def hit(module, args, output, name=name): calls[name] += 1
        handles.append(module.register_forward_hook(hit))
    site(block, state, modulation, lengths, grid, native.freqs, context, words, native_words)
    for handle in handles: handle.remove()
    assert all(v == 1 for v in calls.values()), calls
    optimizer = torch.optim.AdamW(list(sites.parameters()) + list(encoder.enhancement.parameters())
                                 + list(encoder.output_norm.parameters()), lr=1e-4, weight_decay=0.)
    targets = [torch.randn_like(state) for _ in depths]
    first_gradients = {}
    encoder.train()
    for step in range(1, 4):
        optimizer.zero_grad(set_to_none=True)
        words = encoder(tokens)
        loss = words.new_zeros(())
        for index, (depth, site) in enumerate(zip(depths, sites)):
            value = site(native.blocks[depth], state, modulation, lengths, grid,
                native.freqs, context, words, native_words)
            loss = loss + (value - targets[index]).square().mean()
        loss.backward()
        for index, site in enumerate(sites):
            norm = float(site.reader.content.weight.grad.norm())
            assert norm > 0 and torch.isfinite(site.reader.content.weight.grad).all()
            first_gradients.setdefault(f'content_{index}', step)
        enhanced_grads = [p.grad for p in encoder.enhancement.parameters() if p.grad is not None]
        if any(float(g.norm()) > 0 for g in enhanced_grads):
            first_gradients.setdefault('source_enhancement', step)
        assert all(torch.isfinite(g).all() for g in enhanced_grads)
        assert all(p.grad is None for p in qwen.parameters())
        optimizer.step()
    assert first_gradients['source_enhancement'] == 2
    encoder.eval()
    block, site = native.blocks[0], sites[0]
    with torch.no_grad():
        words = encoder(tokens)
        normal = site(block, state, modulation, lengths, grid, native.freqs,
                      context, words, native_words)
        effects = {}
        for mode in ('off', 'physical_attention_off', 'physical_features_off', 'source_mean_values'):
            value = site(block, state, modulation, lengths, grid, native.freqs,
                         context, words, native_words, mode=mode)
            assert torch.isfinite(value).all()
            effects[mode] = float((value - normal).square().mean().sqrt())
            assert effects[mode] > 0
        off = site(block, state, modulation, lengths, grid, native.freqs,
                   context, words, native_words, mode='off')
        reference = block(state, modulation, lengths, grid, native.freqs, context, None)
        torch.testing.assert_close(off, reference, atol=0, rtol=0)
        changed = encoder(changed_tokens)
        assert changed.shape[1] != 0
        state_copy = copy.deepcopy(site.state_dict())
        fresh = JointPhysicalSite(block, 256)
        fresh.load_state_dict(state_copy, strict=True)
        restored = fresh(block, state, modulation, lengths, grid, native.freqs,
                         context, words, native_words)
        torch.testing.assert_close(restored, normal, atol=0, rtol=0)
    report = dict(status='passed_small_component_checks', native_initial_equal=equalities,
        actual_native_call_counts=calls, first_generation_gradients=first_gradients,
        intervention_output_rms=effects, foundation_qwen_frozen=True,
        physical_generation_benefit_proven=False, full_size_gpu_checked=False,
        full_training_pipeline_checked=False, formal_training_submitted=False)
    out = Path(__file__).resolve().parents[1] / 'reports/native_physics_component_checks.json'
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
