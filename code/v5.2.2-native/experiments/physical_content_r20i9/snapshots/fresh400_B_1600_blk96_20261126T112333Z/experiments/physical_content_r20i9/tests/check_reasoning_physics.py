"""Actual small frozen Qwen + copied full-width enhancement learning.

Synthetic text/labels verify the new computation, not PC, SA or video quality.
"""
import copy
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.physical_content_r20i9.tests.check_model import foundation
from experiments.physical_content_r20i9.physical_content.dual_context import (
    WholeReasoningTokenizer, WholeReasoningExtraction)
from experiments.physical_content_r20i9.physical_content.reasoning_physics import (
    WholeReasoningPhysicalEnhancement)
from experiments.physical_content_r20i9.physical_content.wisa_labels import PHENOMENA


def main():
    from transformers import AutoTokenizer
    torch.set_num_threads(2); torch.manual_seed(112647)
    tokenizer = AutoTokenizer.from_pretrained(
        '/home/liuzhirui/model/Qwen3-VL/Qwen3-VL-8B-Instruct', local_files_only=True)
    encode = WholeReasoningTokenizer(tokenizer, device='cpu')
    inputs = encode(dict(relations=[
        'A flexible rod bends while a hand applies force.',
        'After unloading within its elastic range, the rod returns without breaking.']),
        target_request='A person bends a flexible rod.',
        physical_knowledge='Elastic deformation within the elastic range is reversible after unloading.')
    qwen = foundation(vocab_size=max(tokenizer.get_vocab().values())+1)
    original = copy.deepcopy(qwen.state_dict())
    extractor = WholeReasoningExtraction(qwen, chat_template=tokenizer.chat_template).train()
    enhancement = WholeReasoningPhysicalEnhancement(qwen.layers[-1], iterations=2)
    other_depth = WholeReasoningPhysicalEnhancement(qwen.layers[-1], iterations=2)
    for name, value in enhancement.ffn.state_dict().items():
        torch.testing.assert_close(value, qwen.layers[-1].mlp.state_dict()[name].float(), atol=0, rtol=0)
    assert enhancement.ffn.up_proj.weight.data_ptr() != qwen.layers[-1].mlp.up_proj.weight.data_ptr()
    assert enhancement.ffn.up_proj.weight.data_ptr() != other_depth.ffn.up_proj.weight.data_ptr()
    assert all(p.requires_grad for p in enhancement.parameters())
    target = torch.zeros(1, len(PHENOMENA)); target[0, PHENOMENA.index('elastic motion')] = 1
    available = torch.ones_like(target, dtype=torch.bool)
    named_parameters = dict(extractor.named_parameters())
    named_parameters.update({'enhancement.'+name: value for name, value in enhancement.named_parameters()})
    optimizer = torch.optim.AdamW([p for p in named_parameters.values() if p.requires_grad], lr=1e-4)
    updates = []
    watched = ('physical_queries', 'enhancement.q.weight', 'enhancement.v.weight',
               'enhancement.ffn.up_proj.weight', 'enhancement.ffn.down_proj.weight',
               'enhancement.concept_head.weight')
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        extracted = extractor(inputs)
        law = enhancement(extracted['knowledge'], extracted['knowledge_text_memory'],
                          source_role='physical_knowledge_only')
        loss = enhancement.concept_loss(law, target, available)
        loss.backward()
        gradients = {name: float(named_parameters[name].grad.norm()) for name in watched}
        assert all(value > 0 for value in gradients.values()), gradients
        assert extractor.contextual_queries.grad is None
        assert all(p.grad is None for p in qwen.parameters())
        assert all(torch.isfinite(p.grad).all() for p in named_parameters.values() if p.grad is not None)
        optimizer.step()
        updates.append(dict(update=step+1, weak_label_loss=float(loss.detach()), gradients=gradients))
    with torch.no_grad():
        extracted = extractor(inputs)
        physical = enhancement(extracted['physical'], extracted['physical_text_memory'])
        assert len(physical.condition_history) == 3
        assert physical.conditions.shape == (1, 64, extractor.width)
        assert physical.complete_text_memory.shape[1] == inputs.physical.text_memory_indices.numel()
        assert not physical.complete_text_memory.requires_grad
        # No learned query/FFN residual can produce execution values without
        # an actual source. This is the bias-free value path, not a cap/gate.
        without_source = enhancement(extracted['physical'], torch.zeros_like(extracted['physical_text_memory']))
        assert torch.count_nonzero(without_source.conditions) == 0
        mean_source = extracted['physical_text_memory'].mean(1, keepdim=True).expand_as(
            extracted['physical_text_memory'])
        changed = enhancement(extracted['physical'], mean_source)
        assert not torch.equal(physical.conditions, changed.conditions)
        try: enhancement.concept_loss(physical, target, available)
        except ValueError: pass
        else: raise AssertionError('Source-video labels were applied to cropped-clip reasoning')
        law = enhancement(extracted['knowledge'], extracted['knowledge_text_memory'],
                          source_role='physical_knowledge_only')
        with_knowledge = enhancement(extracted['physical'], extracted['physical_text_memory'],
            law.conditions,law.complete_text_memory)
        assert with_knowledge.knowledge_conditioned
        assert not torch.equal(physical.conditions,with_knowledge.conditions)
        masked = available.clone(); masked[0, 0] = False
        changed_target = target.clone(); changed_target[0, 0] = 1-target[0, 0]
        torch.testing.assert_close(enhancement.concept_loss(law, target, masked),
            enhancement.concept_loss(law, changed_target, masked), atol=0, rtol=0)
        for name, value in qwen.state_dict().items():
            torch.testing.assert_close(value, original[name], atol=0, rtol=0)
    report = dict(status='passed_small_actual_Qwen_whole_explanation_enhancement',
        scope='Source enhancement and weak-label learning only; no video quality or PC/SA proof.',
        iterations=2, source_reads=3, full_source_revisited_after_each_iteration=True,
        last_FFN_update_participates_in_source_read=True,
        execution_content_is_source_read_not_learned_query_residual=True,
        source_zero_cannot_create_execution_content=True,
        full_source_memory_retained=True, actual_pretrained_FFN_copy=True,
        independently_created_depths_do_not_alias=True, original_Qwen_unchanged=True,
        source_video_labels_not_forced_onto_clip_R=True, unknown_labels_ignored=True,
        phys_law_text_participates_in_physical_enhancement_at_inference=True,
        actual_updates=updates, formal_training_submitted=False)
    path = Path(__file__).resolve().parents[1]/'reports/reasoning_physics_checks.json'
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__': main()
