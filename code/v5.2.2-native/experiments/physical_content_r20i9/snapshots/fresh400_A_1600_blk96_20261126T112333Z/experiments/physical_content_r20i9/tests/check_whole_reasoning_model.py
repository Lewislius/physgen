"""New whole-R/phys_law computation through an actual small native Wan.

Synthetic foundations/videos test update paths and numerical behavior, not
PC/SA/Joint gains. The canonical training runner is a separate integration.
"""
import copy
import io
import json
from pathlib import Path
import sys
import warnings

import torch

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from experiments.physical_content_r20i9.tests.check_model import foundation,cpu_attention,wm
from experiments.physical_content_r20i9.physical_content.whole_reasoning_model import WholeReasoningPhysicalWan
from experiments.physical_content_r20i9.physical_content.conditions import WholeSourceConditionTokenizer
from experiments.physical_content_r20i9.physical_content.objectives import video_objective
from experiments.physical_content_r20i7.physical_content.objectives import flow_task
from experiments.physical_content_r20i9.physical_content.wisa_labels import PHENOMENA


def main():
    from transformers import AutoTokenizer
    torch.set_num_threads(2);torch.manual_seed(112649)
    warnings.filterwarnings('ignore',message='User provided device_type of .cuda., but CUDA is not available.*')
    tokenizer=AutoTokenizer.from_pretrained('/home/liuzhirui/model/Qwen3-VL/Qwen3-VL-8B-Instruct',local_files_only=True)
    wm.flash_attention=cpu_attention
    official=wm.WanModel(model_type='ti2v',in_dim=48,out_dim=48,dim=24,
        ffn_dim=56,freq_dim=16,text_dim=32,num_heads=3,num_layers=30,text_len=8)
    with torch.no_grad():official.head.head.weight.normal_(0,.1)
    language=foundation(vocab_size=max(tokenizer.get_vocab().values())+1)
    frozen=copy.deepcopy(language.state_dict())
    model=WholeReasoningPhysicalWan(copy.deepcopy(official),language,
        chat_template=tokenizer.chat_template,rank=4).train()
    encode=WholeSourceConditionTokenizer(tokenizer,device='cpu')
    reasoning=['A flexible rod bends while a hand applies force.',
               'After unloading within its elastic range, it returns without breaking.']
    evidence=dict(relations=reasoning,word_strings=' '.join(reasoning).split(),
        native_condition=torch.randn(len(' '.join(reasoning).split()),24),
        phys_law='Elastic deformation can reverse when the applied force is removed within the elastic range.')
    request='A person bends a flexible rod.'
    times=torch.tensor([[0.,.2,.4,.6]]);text=torch.randn(5,32)
    clean=torch.randn(1,48,4,4,4);task=flow_task(clean,torch.randn_like(clean),.5);valid=torch.ones(4,4)
    def prepare(*,target=model,law=True):
        source=dict(evidence)
        if not law:source.pop('phys_law')
        inputs=encode(source,target_request=request,presentation_seconds=.6)
        return target.prepare_content(source,text,video_times=times,target_request=request,source_tokens=inputs)
    with torch.no_grad():
        initial=model(task.noisy,.5,prepare())
        native=official([task.noisy[0]],torch.full((1,16),500.),[text],16)[0][None]
        torch.testing.assert_close(initial,native,atol=0,rtol=0)
        torch.testing.assert_close(model(task.noisy,.5,prepare(law=False)),native,atol=0,rtol=0)
    parameters={n:p for n,p in model.named_parameters() if p.requires_grad}
    optimizer=torch.optim.AdamW(list(parameters.values()),lr=2e-5,eps=1e-8,foreach=False)
    target=torch.zeros(1,len(PHENOMENA));target[0,PHENOMENA.index('elastic motion')]=1
    available=torch.ones_like(target,dtype=torch.bool)
    watched=('extractor.physical_queries','extractor.contextual_queries',
        'enhancements.0.ffn.up_proj.weight','fusions.0.v.weight',
        'physical_sites.0.reader.content.weight','physical_sites.0.reader.v.weight',
        'physical_sites.0.reader.o.weight','physical_sites.0.reader.semantic_value.weight',
        'physical_sites.0.ffn.up.weight','associations.0.query.weight',
        'wan.blocks.0.self_attn.v.lora_b')
    updates=[]
    for update in range(1,4):
        optimizer.zero_grad(set_to_none=True)
        content=prepare();prediction=model(task.noisy,.5,content)
        generation,parts=video_objective(prediction,task,clean,valid,update=32)
        concepts=model.source_concept_loss(content,target,available)
        total=generation+.02*concepts
        total.backward()
        gradients={name:float(parameters[name].grad.norm()) if parameters[name].grad is not None else 0.
                   for name in watched}
        assert gradients['physical_sites.0.reader.content.weight']>0
        assert gradients['extractor.physical_queries']>0
        if update>1:assert all(value>0 for value in gradients.values()),gradients
        assert all(torch.isfinite(p.grad).all() for p in parameters.values() if p.grad is not None)
        assert all(p.grad is None and not p.requires_grad for p in language.parameters())
        assert all(p.grad is None for block in model.wan.blocks for p in block.cross_attn.parameters())
        optimizer.step()
        updates.append(dict(update=update,total=float(total.detach()),concepts=float(concepts.detach()),gradients=gradients))
    # Classification alone is insufficient: check that GENERATION also
    # differentiates through the actual phys_law condition used in the video.
    model.zero_grad(set_to_none=True)
    content=prepare();prediction=model(task.noisy,.5,content)
    _,parts=video_objective(prediction,task,clean,valid,update=32)
    law_gradient=torch.autograd.grad(parts['generation'],content['law_explanations'][0].conditions)[0]
    assert float(law_gradient.norm())>0
    model.eval()
    with torch.no_grad():
        normal=model(task.noisy,.5,prepare())
        no_law=model(task.noisy,.5,prepare(law=False))
        law_effect=float((normal-no_law).norm())
        assert law_effect>0
    restored_language=foundation(vocab_size=max(tokenizer.get_vocab().values())+1)
    restored_language.load_state_dict(frozen)
    restored=WholeReasoningPhysicalWan(copy.deepcopy(official),restored_language,
        chat_template=tokenizer.chat_template,rank=4).eval()
    buffer=io.BytesIO();torch.save(model.learned_checkpoint(),buffer);buffer.seek(0)
    restored.load_learned_checkpoint(torch.load(buffer,weights_only=True))
    with torch.no_grad():
        torch.testing.assert_close(restored(task.noisy,.5,prepare(target=restored)),normal,atol=0,rtol=0)
        for name,value in language.state_dict().items():
            torch.testing.assert_close(value,frozen[name],atol=0,rtol=0)
    report=dict(status='passed_actual_small_new_Wan_R_law_generation_and_updates',
        scope='Synthetic small foundations; canonical training/evaluation runner and full-size model not validated here.',
        initialized_prediction_exactly_native_with_and_without_law=True,
        original_Qwen_unchanged=True,native_caption_weights_frozen=True,
        physical_VO_receive_actual_generation_updates=True,
        actual_updates=updates,phys_law_generation_gradient_norm=float(law_gradient.norm()),
        phys_law_on_off_prediction_difference=law_effect,learned_checkpoint_restore_exact=True,
        formal_training_submitted=False,PC_SA_quality_gain_proven=False)
    path=Path(__file__).resolve().parents[1]/'reports/whole_reasoning_model_checks.json'
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':main()
