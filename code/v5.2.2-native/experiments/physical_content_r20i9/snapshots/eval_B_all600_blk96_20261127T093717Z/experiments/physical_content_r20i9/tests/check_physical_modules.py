"""Actual small Qwen/Wan modules: source dependence, GQA and parameter updates.

This uses production implementations with small random foundations. It checks
the executed path, not VideoPhy scores or pretrained video quality.
"""
import copy
import json
from pathlib import Path
import sys
import types

import torch
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextConfig, Qwen3VLTextModel

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
wan_package = types.ModuleType('wan')
wan_package.__path__ = ['/home/liuzhirui/model/Wan2.2/wan']
sys.modules['wan'] = wan_package
from wan.modules.model import WanModel
from experiments.physical_content_r20i9.physical_content.source_encoder import (
    PhysicalInformationExtraction, ReasoningTokens, ReasoningTokenizer, READING_INSTRUCTION)
from experiments.physical_content_r20i9.physical_content.source_enhancement import PhysicalEnhancementModule
from experiments.physical_content_r20i9.physical_content.physics_reading import PhysicalReadingModule


def main():
    torch.set_num_threads(2)
    torch.manual_seed(112609)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        '/home/liuzhirui/model/Qwen3-VL/Qwen3-VL-8B-Instruct', local_files_only=True)
    evidence = dict(relations=['The flexible rod bends without breaking.'],
                    word_strings='The flexible rod bends without breaking.'.split())
    tokenize = ReasoningTokenizer(tokenizer, device='cpu')
    full_tokens = tokenize(evidence, target_request='A person bends a thin rod.',
                           presentation_seconds=81/24)
    assert len(full_tokens.word_indices) == len(evidence['word_strings'])
    assert full_tokens.target_request == 'A person bends a thin rod.'
    assert full_tokens.reasoning == evidence['relations'][0]

    config = Qwen3VLTextConfig(hidden_size=256, intermediate_size=512,
        num_hidden_layers=2, num_attention_heads=32, num_key_value_heads=8,
        head_dim=8, vocab_size=128, attention_dropout=0., use_cache=False,
        rope_scaling={'rope_type':'default', 'mrope_section':[1,1,2],
                      'mrope_interleaved':True})
    config._attn_implementation = 'sdpa'
    foundation = Qwen3VLTextModel(config).to(dtype=torch.bfloat16)
    original = {name:value.detach().clone() for name,value in foundation.state_dict().items()}
    extractor = PhysicalInformationExtraction(foundation,
        chat_template=tokenizer.chat_template, queries=64, checkpointing=True)
    tokens = ReasoningTokens(torch.tensor([[1,2,3,4,5,6,7,8]]),
        torch.tensor([1,2,3,4,6,7]), tokenizer.chat_template, READING_INSTRUCTION,
        'Synthetic request', 81/24, evidence['relations'][0])
    enhancer = PhysicalEnhancementModule(foundation.layers[-1])
    second_enhancer = PhysicalEnhancementModule(foundation.layers[-1])
    assert enhancer.heads == 32 and enhancer.kv_heads == 8 and enhancer.groups == 4
    assert enhancer.q.weight.data_ptr() != foundation.layers[-1].self_attn.q_proj.weight.data_ptr()
    assert enhancer.q.weight.data_ptr() != second_enhancer.q.weight.data_ptr()
    assert all(p.requires_grad for p in enhancer.parameters())

    wan = WanModel(model_type='ti2v', in_dim=48, out_dim=48, dim=24,
        ffn_dim=56, freq_dim=16, text_dim=32, num_heads=3, num_layers=30, text_len=8)
    wan.requires_grad_(False)
    reader = PhysicalReadingModule(wan.blocks[14], qwen_width=256)
    assert reader.v.weight.requires_grad and reader.o.weight.requires_grad
    assert reader.v.weight.data_ptr() != wan.blocks[14].cross_attn.v.weight.data_ptr()
    assert reader.o.weight.data_ptr() != wan.blocks[14].cross_attn.o.weight.data_ptr()
    torch.testing.assert_close(reader.v.weight, wan.blocks[14].cross_attn.v.weight, atol=0, rtol=0)
    assert reader.v.bias is None and reader.o.bias is None
    semantic, native_words = torch.randn(1,9,24), torch.randn(1,6,24)
    extractor.train(); enhancer.train(); reader.train()
    assert not foundation.training and all(not p.requires_grad for p in foundation.parameters())
    learned = ([extractor.queries] + list(enhancer.parameters())
               + list(reader.parameters()))
    optimizer = torch.optim.AdamW(learned, lr=2e-4, foreach=False)
    desired = torch.randn_like(semantic)
    records=[]
    for step in (1,2,3):
        optimizer.zero_grad(set_to_none=True)
        words, mq = extractor(tokens)
        addresses, content, attention = enhancer(words, mq, return_attention=True)
        assert attention['word_to_mq'].shape == (1,32,6,64)
        assert attention['mq_to_word_logits'].shape == (1,32,64,6)
        assert attention['actual_word_attention'].shape == (1,32,6,6)
        assert torch.count_nonzero(attention['actual_word_attention'].diagonal(dim1=-2,dim2=-1)) == 0
        prediction = reader(semantic, addresses, content, native_words)
        if step == 1: assert torch.count_nonzero(prediction) == 0
        (prediction-desired).square().mean().backward()
        gradients={name:float(param.grad.norm()) if param.grad is not None else 0.
            for name,param in [('MQ',extractor.queries),('enhancement_q',enhancer.q.weight),
                ('value_content',reader.content.weight),('reader_v',reader.v.weight),
                ('reader_o',reader.o.weight)]}
        assert gradients['value_content'] > 0
        if step >= 2:
            assert all(gradients[name] > 0 for name in
                       ('MQ','enhancement_q','reader_v','reader_o'))
        assert all(p.grad is None for p in foundation.parameters())
        assert all(torch.isfinite(p.grad).all() for p in learned if p.grad is not None)
        before = reader.v.weight.detach().clone()
        optimizer.step()
        change=float((before-reader.v.weight.detach()).abs().max())
        if step >= 2: assert change > 0
        records.append(dict(step=step,gradients=gradients,actual_V_update=change))

    extractor.eval(); enhancer.eval(); reader.eval()
    with torch.no_grad():
        words,mq=extractor(tokens)
        _,zero_content=enhancer(torch.zeros_like(words),mq)
        assert torch.count_nonzero(zero_content)==0
        old_words=words.clone(); old_mq=mq.clone()
        extractor.queries.add_(torch.randn_like(extractor.queries)*.03)
        words,mq=extractor(tokens)
        torch.testing.assert_close(old_words,words,atol=0,rtol=0)
        assert not torch.equal(old_mq,mq)
    for name,value in foundation.state_dict().items():
        torch.testing.assert_close(value,original[name],atol=0,rtol=0)
    report=dict(scope='Actual small Qwen/Wan production modules, not real video quality.',
        status='passed',qwen_parameter_updates=False,qwen_lora=False,
        MQ_count=64,GQA_query_heads=32,GQA_key_value_heads=8,
        trainable_independent_VO=True,source_zero_has_no_MQ_value=True,
        query_updates_do_not_change_prefix_word_values=True,updates=records)
    path=Path(__file__).resolve().parents[1]/'reports/physical_module_checks.json'
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':
    main()
