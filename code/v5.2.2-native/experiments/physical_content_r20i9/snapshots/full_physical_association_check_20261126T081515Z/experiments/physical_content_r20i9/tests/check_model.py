"""Actual small whole-video Wan/Qwen generation, ownership and resume checks.

Synthetic random foundations/data verify implementation, not real PC/SA gains.
"""
import copy
from dataclasses import replace
import io
import json
from pathlib import Path
import sys
import types
import warnings

import torch
from torch.nn import functional as F
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextConfig, Qwen3VLTextModel

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
wan_package = types.ModuleType('wan')
wan_package.__path__ = ['/home/liuzhirui/model/Wan2.2/wan']
sys.modules['wan'] = wan_package
import wan.modules.model as wm
from experiments.physical_content_r20i9.physical_content.model import SourcePhysicalWan
from experiments.physical_content_r20i9.physical_content.source_encoder import (
    ReasoningTokens, READING_INSTRUCTION)
from experiments.physical_content_r20i9.physical_content.objectives import video_objective
from experiments.physical_content_r20i7.physical_content.objectives import flow_task


def foundation(vocab_size=128):
    config = Qwen3VLTextConfig(hidden_size=256, intermediate_size=512,
        num_hidden_layers=2, num_attention_heads=32, num_key_value_heads=8,
        head_dim=8, vocab_size=vocab_size, attention_dropout=0., use_cache=False,
        rope_scaling={'rope_type':'default', 'mrope_section':[1,1,2], 'mrope_interleaved':True})
    config._attn_implementation = 'sdpa'
    return Qwen3VLTextModel(config).to(dtype=torch.bfloat16)


def cpu_attention(q, k, v, k_lens=None, **kwargs):
    if k_lens is not None and not bool((k_lens == k.shape[1]).all()):
        raise ValueError('No padded fixture sequences')
    return F.scaled_dot_product_attention(q.transpose(1,2), k.transpose(1,2),
                                          v.transpose(1,2)).transpose(1,2)


def main():
    warnings.filterwarnings('ignore', message='User provided device_type of .cuda., but CUDA is not available.*')
    torch.set_num_threads(2); torch.manual_seed(112619)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        '/home/liuzhirui/model/Qwen3-VL/Qwen3-VL-8B-Instruct', local_files_only=True)
    wm.flash_attention = cpu_attention
    official = wm.WanModel(model_type='ti2v', in_dim=48, out_dim=48, dim=24,
        ffn_dim=56, freq_dim=16, text_dim=32, num_heads=3, num_layers=30, text_len=8)
    with torch.no_grad(): official.head.head.weight.normal_(0, .1)
    qwen = foundation(); qwen_state = copy.deepcopy(qwen.state_dict())
    model = SourcePhysicalWan(copy.deepcopy(official), qwen,
        chat_template=tokenizer.chat_template, queries=64, rank=4).train()
    evidence = dict(relations=['The rod bends without breaking under force.'],
        native_condition=torch.randn(7,24))
    request = 'A person bends a flexible rod.'
    tokens = ReasoningTokens(torch.tensor([[1,2,3,4,5,6,7,8,9]]),
        torch.tensor([1,2,3,4,5,7,8]), tokenizer.chat_template, READING_INSTRUCTION,
        request, .6, evidence['relations'][0])
    clean = torch.randn(1,48,4,4,4)
    task = flow_task(clean, torch.randn_like(clean), .5)
    valid, times, text = torch.ones(4,4), torch.tensor([[0.,.2,.4,.6]]), torch.randn(5,32)
    def prepare(target=model, mode='normal', source=tokens):
        return target.prepare_content(evidence,text,video_times=times,target_request=request,
                                      source_tokens=source,mode=mode)
    with torch.no_grad():
        initial = model(task.noisy,.5,prepare())
        native = official([task.noisy[0]],torch.full((1,16),500.),[text],16)[0][None]
        torch.testing.assert_close(initial,native,atol=0,rtol=0)
        # CPU BF16 uses the real Wan blocks through the same time embedding
        # path; the official whole-model entry itself assumes CUDA autocast.
        with torch.autocast('cpu',dtype=torch.bfloat16,cache_enabled=False):
            zero = model(task.noisy,.5,prepare())
            native_only = model(task.noisy,.5,prepare(mode='off'))
        torch.testing.assert_close(zero,native_only,atol=0,rtol=0)
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(trainable) == len({p.data_ptr() for p in trainable})
    assert not model.extractor.foundation.training
    assert not any(p.requires_grad for p in model.extractor.foundation.parameters())
    for depth, site in zip(model.sites,model.physical_sites):
        torch.testing.assert_close(site.ffn.up.weight,official.blocks[depth].ffn[0].weight,atol=0,rtol=0)
        assert site.ffn.up.weight.data_ptr() != model.wan.blocks[depth].ffn[0].base.weight.data_ptr()
        assert site.reader.v.weight.requires_grad and site.reader.o.weight.requires_grad
    optimizer = torch.optim.AdamW(trainable,lr=2e-5,eps=1e-8,weight_decay=.01,foreach=False)
    names = ('extractor.queries','enhancements.0.q.weight',
        'physical_sites.0.reader.content.weight','physical_sites.0.reader.v.weight',
        'physical_sites.0.reader.o.weight','physical_sites.0.ffn.up.weight',
        'associations.0.query.weight',
        'wan.blocks.0.self_attn.v.lora_b')
    updates=[]
    for step in (1,2,3):
        optimizer.zero_grad(set_to_none=True)
        prediction=model(task.noisy,.5,prepare())
        total,_=video_objective(prediction,task,clean,valid,update=32)
        total.backward()
        named=dict(model.named_parameters())
        grads={n:float(named[n].grad.norm()) if named[n].grad is not None else 0. for n in names}
        assert grads[names[2]] > 0 and grads[names[-1]] > 0
        if step > 1: assert all(g > 0 for g in grads.values()),grads
        assert all(p.grad is None for p in model.extractor.foundation.parameters())
        assert all(p.grad is None for b in model.wan.blocks for p in b.cross_attn.parameters())
        assert all(torch.isfinite(p.grad).all() for p in trainable if p.grad is not None)
        optimizer.step();updates.append(dict(step=step,loss=float(total.detach()),gradients=grads))
    equality=[]
    for enabled in (True,False):
        model.checkpointing=model.extractor.checkpointing=enabled
        model.zero_grad(set_to_none=True)
        prediction=model(task.noisy,.5,prepare())
        total,_=video_objective(prediction,task,clean,valid,update=32)
        total.backward()
        equality.append((prediction.detach(),{n:p.grad.detach().clone() for n,p in model.named_parameters()
                                              if p.grad is not None}))
    torch.testing.assert_close(equality[0][0],equality[1][0],atol=0,rtol=0)
    assert equality[0][1].keys() == equality[1][1].keys()
    for name,value in equality[0][1].items():
        torch.testing.assert_close(value,equality[1][1][name],atol=0,rtol=0)
    model.checkpointing=model.extractor.checkpointing=True
    for name,p in model.extractor.foundation.state_dict().items():
        torch.testing.assert_close(p,qwen_state[name],atol=0,rtol=0)
    for wrong in (replace(tokens,reasoning='Another reasoning of matching length.'),
                  replace(tokens,target_request='A different request.'),
                  replace(tokens,presentation_seconds=5.)):
        try: prepare(source=wrong)
        except ValueError: pass
        else: raise AssertionError('Mismatched actual source/context was accepted')
    process_gradients={}
    for sigma in (.1,.5):
        model.zero_grad(set_to_none=True)
        probe=flow_task(clean,torch.randn_like(clean),sigma)
        prediction=model(probe.noisy,sigma,prepare())
        _,terms=video_objective(prediction,probe,clean,valid,update=32)
        gradients=torch.autograd.grad(terms['weighted_process'],[named[n] for n in names])
        process_gradients[str(sigma)]={n:float(g.norm()) for n,g in zip(names,gradients)}
        assert all(g > 0 for g in process_gradients[str(sigma)].values())
    model.zero_grad(set_to_none=True)
    null=model.prepare_content({'relations':['']},torch.randn_like(text),
                                video_times=times,target_request='')
    total,_=video_objective(model(task.noisy,.5,null),task,clean,valid,update=32,physical_present=False)
    total.backward()
    assert named[names[-1]].grad.norm() > 0
    assert all(p.grad is None for n,p in model.named_parameters() if not n.startswith('wan.'))
    model.eval();language=foundation();language.load_state_dict(qwen_state)
    restored=SourcePhysicalWan(copy.deepcopy(official),language,
        chat_template=tokenizer.chat_template,queries=64,rank=4).eval()
    buffer=io.BytesIO();torch.save(model.learned_checkpoint(),buffer);buffer.seek(0)
    restored.load_learned_checkpoint(torch.load(buffer,weights_only=True))
    controls={}
    with torch.no_grad():
        baseline=model(task.noisy,.5,prepare())
        replay=restored(task.noisy,.5,prepare(target=restored))
        torch.testing.assert_close(baseline,replay,atol=0,rtol=0)
        parameters={n:p.detach().clone() for n,p in model.named_parameters()}
        for mode in model.modes:
            if mode == 'normal': continue
            prediction=model(task.noisy,.5,prepare(mode=mode))
            controls[mode]=float((prediction-baseline).norm())
            assert controls[mode] > 0,(mode,controls)
        torch.testing.assert_close(model(task.noisy,.5,prepare()),baseline,atol=0,rtol=0)
        for n,p in model.named_parameters():
            torch.testing.assert_close(p,parameters[n],atol=0,rtol=0)
    report=dict(status='passed_actual_small_whole_video_Wan_Qwen',
        scope='Synthetic random small foundations, not real video quality/metrics.',
        initialized_prediction_exactly_native=True,qwen_weights_unchanged=True,
        BF16_zero_source_matches_actual_native_block_path=True,
        native_caption_weights_frozen=True,learned_parameter_storage_independent=True,
        original_words_preserved=True,nested_checkpoint_forward_backward_equal=True,
        mismatched_R_request_time_rejected=True,actual_FM_process_updates=updates,
        process_gradients=process_gradients,joint_null_updates_native_only=True,
        full_recipe_weights_restore_exact=True,stateless_controls=controls,
        formal_training_submitted=False,quality_or_PC_SA_gain_proven=False)
    (HERE/'reports/model_checks.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__': main()
