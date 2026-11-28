"""Actual frozen Qwen: request isolation and independent whole-R query learning."""
import copy
from dataclasses import replace
import json
from pathlib import Path
import sys

import torch

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from experiments.physical_content_r20i9.tests.check_model import foundation
from experiments.physical_content_r20i9.physical_content.dual_context import (
    WholeReasoningTokenizer,WholeReasoningExtraction)


def main():
    torch.set_num_threads(2);torch.manual_seed(112664)
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(
        '/home/liuzhirui/model/Qwen3-VL/Qwen3-VL-8B-Instruct',local_files_only=True)
    encode=WholeReasoningTokenizer(tokenizer,device='cpu')
    evidence=dict(relations=['The flexible rod bends under load.',
                             'After the load is removed, it returns without breaking.'])
    first=encode(evidence,target_request='A person bends a rubber rod.')
    changed_request=encode(evidence,target_request='A long detailed unrelated request about a boat and a lake.')
    assert torch.equal(first.physical.input_ids,changed_request.physical.input_ids)
    assert not torch.equal(first.contextual.input_ids,changed_request.contextual.input_ids)
    assert first.physical.request_context is None
    qwen=foundation(vocab_size=max(tokenizer.get_vocab().values())+1)
    original=copy.deepcopy(qwen.state_dict())
    model=WholeReasoningExtraction(qwen,chat_template=tokenizer.chat_template).eval()
    with torch.no_grad():
        a=model(first);b=model(changed_request)
        torch.testing.assert_close(a['physical'],b['physical'],atol=0,rtol=0)
        torch.testing.assert_close(a['physical_text_memory'],b['physical_text_memory'],atol=0,rtol=0)
        assert a['physical_text_memory'].shape[1]==first.physical.text_memory_indices.numel()
        assert not a['physical_text_memory'].requires_grad
        assert not torch.equal(a['contextual'],b['contextual'])
        other=encode(dict(relations=['The rigid glass rod fractures under the load.']),
                     target_request='A person bends a rubber rod.')
        c=model(other)
        assert not torch.equal(a['physical'],c['physical'])
        knowledge='Elastic deformation within the elastic range can reverse after unloading.'
        augmented=encode(evidence,target_request='A person bends a rubber rod.',
                         physical_knowledge=knowledge)
        augmented_output=model(augmented)
        torch.testing.assert_close(a['physical'],augmented_output['physical'],atol=0,rtol=0)
        torch.testing.assert_close(a['physical_text_memory'],augmented_output['physical_text_memory'],atol=0,rtol=0)
        torch.testing.assert_close(a['contextual'],augmented_output['contextual'],atol=0,rtol=0)
        assert augmented_output['knowledge'].shape==a['physical'].shape
        assert augmented.knowledge.request_context is None
        assert augmented.knowledge.full_reasoning==knowledge
    malformed=replace(first,physical=replace(first.physical,request_context='leaked request'))
    try:model(malformed)
    except ValueError:pass
    else:raise AssertionError('Request-context physical input was accepted')
    model.train()
    output=model(augmented)
    objective=sum((value*torch.randn_like(value)).mean() for value in output.values())
    objective.backward()
    gradients={name:float(p.grad.norm()) for name,p in
        [('contextual64',model.contextual_queries),('physical64',model.physical_queries)]}
    assert all(value>0 for value in gradients.values())
    assert not model.foundation.training
    assert all(not p.requires_grad and p.grad is None for p in model.foundation.parameters())
    for name,value in model.foundation.state_dict().items():
        torch.testing.assert_close(value,original[name],atol=0,rtol=0)
    report=dict(status='passed_actual_small_Qwen_context_isolation',
        scope='Source extraction only, not physical generation or quality proof.',
        contextual_MQ=64,physical_MQ=64,Qwen_weights_frozen=True,
        physical_token_input_independent_of_request=True,
        physical_query_output_bitwise_equal_when_only_request_changes=True,
        full_R_change_alters_physical_queries=True,no_request_prefix_KV_reuse=True,
        optional_phys_law_has_its_own_input_context=True,
        adding_phys_law_does_not_change_R_only_extraction=True,
        optional_knowledge_reuses_physical64_not_a_third_query_bank=True,
        immutable_complete_reasoning_memory_retained=True,
        both_query_banks_receive_gradient=gradients,formal_training_submitted=False)
    p=Path(__file__).resolve().parents[1]/'reports/dual_context_checks.json'
    p.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':main()
