"""Check the explicitly requested IT9 copied-Qwen input-position repair."""
import copy
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.physical_content_r20i9_2.tests.foundations import foundation
from experiments.physical_content_r20i9_2.physical_content.dual_context import (
    WholeReasoningTokenizer, WholeReasoningExtraction)
from experiments.physical_content_r20i9_2.physical_content.aligned_source import (
    InputAlignedWholeReasoningExtraction)


def main():
    torch.set_num_threads(2)
    torch.manual_seed(112779)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        '/home/liuzhirui/model/Qwen3-VL/Qwen3-VL-8B-Instruct', local_files_only=True)
    encode = WholeReasoningTokenizer(tokenizer, device='cpu')
    evidence = dict(relations=['A flexible rod bends under an applied load.',
        'When that load is removed, the elastic rod recovers without breaking.'])
    inputs = encode(evidence, target_request='A person bends a flexible rod.')
    other_request = encode(evidence, target_request='A completely different long request about a boat.')
    qwen = foundation(vocab_size=max(tokenizer.get_vocab().values()) + 1)
    before = copy.deepcopy(qwen.state_dict())
    original = WholeReasoningExtraction(qwen, chat_template=tokenizer.chat_template).eval()
    rng_before = torch.random.get_rng_state().clone()
    aligned = InputAlignedWholeReasoningExtraction(original).eval()
    torch.testing.assert_close(torch.random.get_rng_state(), rng_before, atol=0, rtol=0)
    assert aligned.foundation is original.foundation
    assert aligned.physical_queries is original.physical_queries
    assert aligned.contextual_queries is original.contextual_queries
    captured = []

    def capture(module, args, kwargs):
        state = kwargs['hidden_states'] if 'hidden_states' in kwargs else args[0]
        captured.append(state.detach().clone())

    with torch.no_grad():
        old = original(inputs)
        handle = qwen.layers[-1].register_forward_pre_hook(capture, with_kwargs=True)
        try:
            actual = aligned(inputs)
        finally:
            handle.remove()
        assert len(captured) == 2
        physical_input = captured[1]
        torch.testing.assert_close(actual['physical'], physical_input[:, -64:].float(), atol=0, rtol=0)
        torch.testing.assert_close(actual['physical_text_memory'],
            physical_input[:, inputs.physical.text_memory_indices].float(), atol=0, rtol=0)
        torch.testing.assert_close(actual['reasoning_word_memory'],
            physical_input[:, inputs.physical.word_memory_indices].float(), atol=0, rtol=0)
        torch.testing.assert_close(actual['contextual'], old['contextual'], atol=0, rtol=0)
        assert not torch.equal(actual['physical'], old['physical'])
        changed_request = aligned(other_request)
        for name in ('physical', 'physical_text_memory', 'reasoning_word_memory'):
            torch.testing.assert_close(actual[name], changed_request[name], atol=0, rtol=0)
        assert not torch.equal(actual['contextual'], changed_request['contextual'])
        augmented = encode(evidence, target_request=inputs.contextual.request_context,
            physical_knowledge='Elastic deformation within the elastic range can reverse after unloading.')
        captured.clear()
        handle = qwen.layers[-1].register_forward_pre_hook(capture, with_kwargs=True)
        try:
            law = aligned(augmented)
        finally:
            handle.remove()
        assert len(captured) == 3
        torch.testing.assert_close(law['knowledge'], captured[2][:, -64:].float(), atol=0, rtol=0)
        torch.testing.assert_close(law['knowledge_text_memory'],
            captured[2][:, augmented.knowledge.text_memory_indices].float(), atol=0, rtol=0)
    aligned.train()
    aligned.checkpointing = False
    ordinary = aligned(inputs)
    directions = {name: torch.randn_like(ordinary[name]) for name in ('contextual', 'physical')}
    sum((ordinary[name] * directions[name]).mean() for name in directions).backward()
    ordinary_gradients = {name: getattr(aligned, name).grad.detach().clone()
                         for name in ('contextual_queries', 'physical_queries')}
    aligned.zero_grad(set_to_none=True)
    aligned.checkpointing = True
    recomputed = aligned(inputs)
    for name in ordinary:
        torch.testing.assert_close(ordinary[name], recomputed[name], atol=0, rtol=0)
    sum((recomputed[name] * directions[name]).mean() for name in directions).backward()
    gradients = {}
    for name, reference in ordinary_gradients.items():
        current = getattr(aligned, name).grad
        torch.testing.assert_close(current, reference, atol=0, rtol=0)
        gradients[name] = float(current.norm())
        assert gradients[name] > 0
    assert not aligned.foundation.training
    assert all(not p.requires_grad and p.grad is None for p in qwen.parameters())
    for name, value in qwen.state_dict().items():
        torch.testing.assert_close(value, before[name], atol=0, rtol=0)
    report = dict(status='passed_IT9_source_input_alignment_only',
        actual_official_small_Qwen=True, full_size_GPU_checked=False,
        source_recipe=aligned.source_recipe(), contextual_view_bitwise_unchanged=True,
        physical_MQ_and_full_R_equal_real_last_decoder_input=True,
        law_MQ_and_full_text_equal_real_last_decoder_input=True,
        physical_view_independent_of_request=True, no_new_query_initialization=True,
        checkpointed_forward_and_gradients_bitwise_equal=True,
        original_Qwen_parameters_frozen_and_unchanged=True,
        actual_query_gradients=gradients, no_new_feature_cache_or_API=True,
        physical_generation_or_quality_benefit_proven=False,
        formal_training_submitted=False)
    path = Path(__file__).resolve().parents[1] / 'reports/aligned_source_checks.json'
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
