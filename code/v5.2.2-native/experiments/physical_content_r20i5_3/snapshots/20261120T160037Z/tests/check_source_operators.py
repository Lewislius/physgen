"""Actual small Wan execution contracts, not a generated-quality benchmark."""
import copy
import importlib
import json
from pathlib import Path
import sys
import tempfile
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import bootstrap
from physical_content.common import load_config
from physical_content.grounded_physics import native_block_with_read_state
from physical_content.model import PhysicalModel
from physical_content.objectives import backward_micro
from physical_content.process_supervision import observed_state_loss
from physical_content.conditioning_schedule import condition_mode
from physical_content.checkpointing import save_checkpoint,load_model_state
from physical_content.wan_loader import ensure_wan_namespace
from guidance import guided_velocity


def main():
    torch.set_num_threads(2); torch.manual_seed(119)
    ensure_wan_namespace({'paths':{'wan_code':'/home/liuzhirui/model/Wan2.2'}})
    with patch.object(torch.cuda,'current_device',lambda:0):
        wan=importlib.import_module('wan.modules.model')
    wan.flash_attention=lambda q,k,v,**kw: F.scaled_dot_product_attention(
        q.transpose(1,2).float(),k.transpose(1,2).float(),v.transpose(1,2).float()).transpose(1,2)
    base=wan.WanModel(model_type='t2v',dim=128,ffn_dim=256,num_heads=4,num_layers=30,
        text_len=12,text_dim=64,freq_dim=16,in_dim=4,out_dim=4,patch_size=(1,2,2)).eval()
    torch.nn.init.normal_(base.head.head.weight,std=.04)
    cfg=load_config(ROOT/'configs/r20it5_3.yaml')
    cfg['model'].update(width=128,ffn_width=256,native_heads=4,qwen_width=32,
                        q_tokens=8,q_heads=4,grounded_heads=2)
    interface=dict(mean=torch.zeros(32),scale=torch.tensor(1.),native_scale=1.3)
    model=PhysicalModel(cfg,device='cpu',wan=copy.deepcopy(base),interface=interface)
    evidence=dict(words=torch.randn(6,32),request_words=torch.randn(5,32),
        native_condition=torch.randn(6,128)*.1,word_groups=torch.tensor([0,0,0,1,1,1]))
    sample=dict(latent=torch.randn(1,4,3,4,10),valid=torch.ones(4,10),
        times=torch.arange(3)[None]/6,text=torch.randn(1,7,64))
    sigma,noise=torch.tensor(.5),torch.randn_like(sample['latent'])
    noisy=(1-sigma)*sample['latent']+sigma*noise

    # Distinct native depths, actual raw post-text state, and anisotropic RoPE.
    state=torch.randn(1,30,128); mod=torch.randn(1,30,6,128)*.05
    grid=torch.tensor([[3,2,5]]); lengths=torch.tensor([30]); context=torch.randn(1,7,128)
    captured={}
    handle=base.blocks[7].norm2.register_forward_pre_hook(
        lambda module,args: captured.update(semantic=args[0].detach().clone()))
    expected=base.blocks[7](state,mod,lengths,grid,base.freqs,context,None)
    handle.remove()
    actual,semantic=native_block_with_read_state(base.blocks[7],state,mod,lengths,grid,base.freqs,context)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    torch.testing.assert_close(semantic,captured['semantic'],rtol=0,atol=0)
    for index,depth in enumerate(model.injection_layers):
        for name,p in model.physical_blocks[index].native.named_parameters():
            original=dict(base.blocks[depth].named_parameters())[name]
            torch.testing.assert_close(p,original,rtol=0,atol=0)
            assert p.data_ptr()!=original.data_ptr()
        reader=model.physical_blocks[index].conditioning
        for field,original in (('query',base.blocks[depth].cross_attn.q),
                               ('key',base.blocks[depth].cross_attn.k),
                               ('value',base.blocks[depth].cross_attn.v)):
            torch.testing.assert_close(getattr(reader,field).weight,original.weight,rtol=0,atol=0)
    with torch.no_grad():
        content,groups=model.prepare_content(evidence,sample['text'])
        assert content['routing'] is content['execution']
        initial,_=model.velocity(noisy,None,sample['text'],sigma,content,groups,sample['times'])
        off,_=model.velocity(noisy,None,sample['text'],sigma,content,groups,sample['times'],physical_mode='off')
        torch.testing.assert_close(initial,off,rtol=0,atol=0)
        # A query cannot invent values that are absent from a constant source.
        constant=torch.randn(1,1,128).expand(1,6,128)
        selected=model.enhancement.select(torch.randn(1,8,128),constant,groups,evidence['word_groups'])
        torch.testing.assert_close(selected,constant[:,:1].expand_as(selected),rtol=1e-5,atol=1e-6)

    before=model.base_bank.hashes(full=False)
    model.set_phase(127)
    assert not any(p.requires_grad for p in model.wan.parameters())
    model.set_phase(128)
    optimizer=torch.optim.AdamW(model.optim_groups(),eps=1e-8,foreach=False)
    cfg['loss']['order_weight']=0.
    required=['enhancement.seed','enhancement.query_project.weight','enhancement.content_project.weight',
              'enhancement.source_query.weight','enhancement.source_key.weight']
    for i in range(5):
        required += [f'physical_blocks.{i}.'+name for name in (
            'conditioning.context_output.weight','conditioning.content_context.weight',
            'conditioning.video_context.weight','conditioning.query.weight',
            'query_update.weight','key_update.weight','query_mixing.weight','key_mixing.weight',
            'native.self_attn.v.weight','native.ffn.0.weight','native.cross_attn.q.weight',
            'native.cross_attn.k.weight','native.cross_attn.v.weight','native.cross_attn.o.weight')]
    named=dict(model.named_parameters()); gradients={}
    for step in range(4):
        optimizer.zero_grad(set_to_none=True)
        backward_micro(model,evidence,sample,sample['text'],sigma,noise,0.,1)
        if step==3:
            gradients={n:float(named[n].grad.norm()) if named[n].grad is not None else 0. for n in required}
            assert all(v>0 for v in gradients.values()), {n:v for n,v in gradients.items() if v<=0}
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
    model.assert_base_unchanged(before)
    cfg['loss']['order_weight']=.15
    optimizer.zero_grad(set_to_none=True)
    content,groups=model.prepare_content(evidence,sample['text'])
    prediction,_=model.velocity(noisy,None,sample['text'],sigma,content,groups,sample['times'])
    process,_=observed_state_loss(noisy-sigma*prediction,sample['latent'],sample['valid'],cell=4)
    process.backward()
    process_names=['enhancement.content_project.weight','enhancement.query_project.weight',
                   'physical_blocks.0.query_update.weight','physical_blocks.0.native.self_attn.v.weight']
    process_grad={n:float(named[n].grad.norm()) for n in process_names}
    assert all(v>0 for v in process_grad.values())

    # Generation must use the matching-depth post-native-text state, not a
    # normalized pre-text state plus a residual with different units.
    inputs={}; post_text={}; actual_inputs={}; handles=[]
    for depth,physical in zip(model.injection_layers,model.physical_blocks):
        handles.append(model.wan.blocks[depth].register_forward_pre_hook(
            lambda m,a,d=depth: inputs.update({d:a[0].detach().clone()})))
        handles.append(model.wan.blocks[depth].norm2.register_forward_pre_hook(
            lambda m,a,d=depth: post_text.update({d:a[0].detach().clone()})))
        handles.append(physical.register_forward_pre_hook(
            lambda m,a,d=depth: actual_inputs.update({d:(a[0].detach().clone(),a[1].detach().clone())})))
    # Injection-site helpers call native submodules directly, so record block
    # input from norm1 (which receives exactly the raw native block input).
    for depth in model.injection_layers:
        handles.append(model.wan.blocks[depth].norm1.register_forward_pre_hook(
            lambda m,a,d=depth: inputs.update({d:a[0].detach().clone()})))
    with torch.no_grad():
        model.velocity(noisy,None,sample['text'],sigma,content,groups,sample['times'])
    for h in handles:h.remove()
    for depth,(raw,sem) in actual_inputs.items():
        torch.testing.assert_close(raw,inputs[depth],rtol=0,atol=0)
        torch.testing.assert_close(sem,post_text[depth],rtol=0,atol=0)
    assert set(actual_inputs)==set(model.injection_layers)

    physical=model.physical_blocks[0]
    with torch.no_grad():
        common=torch.randn(1,1,128).expand_as(state)
        q,k=torch.randn_like(state),torch.randn_like(state)
        qc,kc=physical.condition_operators(q,k,common)
        assert (qc-q).std(1).norm()>0
        assert (kc-k).std(1).norm()>0
        qz,kz=physical.condition_operators(torch.zeros_like(q),torch.zeros_like(k),common)
        assert qz.abs().max()==0 and kz.abs().max()==0
        read=physical.conditioning(semantic,content['routing'],content['execution'])
        permutation=torch.randperm(content['routing'].shape[1])
        reordered=physical.conditioning(semantic,content['routing'][:,permutation],content['execution'][:,permutation])
        torch.testing.assert_close(read,reordered,rtol=2e-5,atol=2e-6)
        # Equal real visual values cannot gain an invented image-value residual.
        constant_block=copy.deepcopy(physical)
        constant_block.native.self_attn.v.weight.zero_()
        constant_block.native.self_attn.v.bias.normal_()
        hint,_=constant_block(state,semantic,mod,lengths,grid,base.freqs,context,
                              content['routing'],content['execution'])
        assert hint.abs().max()<2e-5, hint.abs().max()
        constant_error=float(hint.abs().max())

    optimizer.zero_grad(set_to_none=True)
    text_only=backward_micro(model,evidence,sample,sample['text'],sigma,noise,.03,1,physical_off=True)
    assert text_only['weighted_route']==0 and text_only['write_relative_rms_max']==0
    assert all(p.grad is None or p.grad.norm()==0 for n,p in model.named_parameters() if not n.startswith('wan.'))
    assert any(p.grad is not None and p.grad.norm()>0 for n,p in model.named_parameters() if n.startswith('wan.'))
    with torch.no_grad():
        content,groups=model.prepare_content(evidence,sample['text'])
        null_text=torch.zeros_like(sample['text'])
        empty,eg=model.prepare_content(dict(evidence,relations=[]),null_text)
        vn,_=model.velocity(noisy,None,null_text,sigma,empty,eg,sample['times'],physical_mode='off')
        v0,_=model.velocity(noisy,None,sample['text'],sigma,content,groups,sample['times'],physical_mode='off')
        vc,_=model.velocity(noisy,None,sample['text'],sigma,content,groups,sample['times'])
        for strength in (0.,1.,5.):
            got=guided_velocity(model,noisy,None,sample['text'],null_text,sigma,content,groups,empty,eg,
                                sample['times'],physical_scale=strength)
            expected=vn+5*(v0-vn)+strength*(vc-v0)
            torch.testing.assert_close(got,expected,rtol=1e-5,atol=1e-6)
    with tempfile.TemporaryDirectory() as folder:
        path=save_checkpoint(model,optimizer,cfg,folder,4,16)
        restored=PhysicalModel(cfg,device='cpu',wan=copy.deepcopy(base),interface=interface)
        load_model_state(restored,torch.load(path,map_location='cpu',weights_only=False))
        with torch.no_grad():
            rc,rg=restored.prepare_content(evidence,sample['text'])
            restored_value,_=restored.velocity(noisy,None,sample['text'],sigma,rc,rg,sample['times'])
            torch.testing.assert_close(restored_value,vc,rtol=0,atol=0)
    # The actual production sampler and provenance/resume logic are exercised
    # with this real small model. Only device and external video/data IO differ.
    import infer
    assert Path(infer.__file__).resolve().parent==ROOT
    policy=cfg['inference']; cfg['inference']=dict(policy,steps=2)
    cases=[dict(id='VP001',caption='first case'),dict(id='VP002',caption='second case')]
    def inputs(case,task):
        text=sample['text']+(.1 if case['id']=='VP002' else 0.)
        return dict(text=text,null_text=torch.zeros_like(text),times=sample['times'][0]),dict(
            id=case['id'],duration=1.,image=None)
    class Cache:
        def input(self,item,**kwargs):
            return dict(evidence,relations=[] if kwargs.get('drop') else ['physical process'])
    def decoder(value):
        return value[0,:3].permute(1,0,2,3)
    with tempfile.TemporaryDirectory() as folder, \
            patch.object(torch.Tensor,'cuda',lambda self,*a,**kw:self), \
            patch.object(torch,'autocast',lambda *a,**kw:nullcontext()), \
            patch.object(infer,'case_input',inputs), \
            patch.object(infer,'load_noise',lambda case:noise.clone()), \
            patch.object(infer,'write_video',lambda frames,path:path.write_bytes(b'test')), \
            patch.object(infer,'verify_video',lambda path:None):
        args=SimpleNamespace(checkpoint=Path('cpu_test_only.pt'),suite='videophy40',
                             output=Path(folder),control_cache=None)
        for mode in ('normal','no_c','reasoning_swapped','context_off'):
            output=args.output/mode
            infer.generate_selected(model,decoder,Cache(),cfg,{'cases':cases},cases,args,400,cfg['revision'],mode,output)
            assert json.loads((output/'videophy40/summary.json').read_text())['completed_cases']==2
            with patch.object(model,'velocity',side_effect=AssertionError('unexpected regeneration')):
                infer.generate_selected(model,decoder,Cache(),cfg,{'cases':cases},cases,args,400,cfg['revision'],mode,output)
    cfg['inference']=policy
    report=dict(passed=True,source_and_injection_depths=list(model.injection_layers),
        native_arithmetic_unchanged=True,actual_post_text_state_checked=True,
        initial_native_equivalence=True,original_native_parameters_unchanged=True,
        generation_only_gradients=gradients,process_only_gradients=process_grad,
        C_slot_permutation_invariant=True,constant_visual_values_hint_max=constant_error,
        text_only_arm_updates_only_video_lora=True,exact_checkpoint_roundtrip=True,
        production_sampler_two_cases_four_modes_and_resume=True,
        physical_guidance_endpoints=[0,1,5],quality_improvement_proven=False,
        full_size_GPU_checked=False,new_training_submitted=False)
    (ROOT/'reports/source_operator_checks.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('generation_only_gradients','process_only_gradients')}))


if __name__=='__main__':main()
