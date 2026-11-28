"""CPU actual-Wan integration, geometry, gradients and objective contracts."""
import copy
import importlib
import json
from pathlib import Path
import sys
import tempfile
import types
from unittest.mock import patch
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import bootstrap
from physical_content.model import PhysicalModel
from physical_content.objectives import objective_terms,backward_micro
from physical_content.process_supervision import process_loss
from physical_content.grounded_physics import split_heads
from train import conditioning_arm, save, lr_multiplier
from sampling import sample as sample_video


def main():
    torch.set_num_threads(2);torch.manual_seed(6221)
    package=types.ModuleType('wan');package.__path__=['/home/liuzhirui/model/Wan2.2/wan']
    package.__package__='wan';sys.modules.setdefault('wan',package)
    with patch.object(torch.cuda,'current_device',lambda:0):
        module=importlib.import_module('wan.modules.model')
    module.flash_attention=lambda q,k,v,**kw:F.scaled_dot_product_attention(
        q.transpose(1,2).float(),k.transpose(1,2).float(),v.transpose(1,2).float()).transpose(1,2)
    base=module.WanModel(model_type='t2v',dim=128,ffn_dim=256,num_heads=4,
        num_layers=30,text_len=12,text_dim=64,freq_dim=16,in_dim=4,out_dim=4,
        patch_size=(1,2,2)).eval()
    torch.nn.init.normal_(base.head.head.weight,std=.04)
    cfg=json.loads((ROOT/'configs/r20it6_2.json').read_text())
    cfg['model'].update(qwen_width=32,q_heads=4,q_tokens=5)
    cfg['loss']['state_cell']=2
    interface=dict(mean=torch.zeros(32),scale=torch.tensor(1.))
    model=PhysicalModel(cfg,device='cpu',wan=copy.deepcopy(base),interface=interface)
    model.checkpointing=False
    report={'status':'running','quality_proven':False,'weights_saved':False,'checks':{}}
    checks=report['checks']
    evidence=dict(words=torch.randn(7,32),request_words=torch.randn(4,32),
        native_condition=torch.randn(7,128),relations=['complete correct reasoning'],caption='original request')
    null_evidence=dict(evidence,relations=[''],caption='')
    caption=torch.randn(1,7,64);null_text=torch.randn(1,2,64)
    sigma=torch.tensor(.5);noisy=torch.randn(1,4,5,4,6)
    content=model.prepare_content(evidence,caption)
    with torch.no_grad():
        normal,_=model(noisy,sigma,content)
        off,_=model(noisy,sigma,content,mode='off')
        torch.testing.assert_close(normal,off,atol=0,rtol=0)
    checks['initial_exact_native_forward']=True
    # Off is compared against the OFFICIAL block, not only our own normal arm.
    for depth,p in zip(model.injection_layers,model.physical_blocks):
        state=torch.randn(1,30,128);mod=torch.randn(1,30,6,128)*.1
        lengths=torch.tensor([30]);grid=torch.tensor([[5,2,3]])
        native=model.wan.blocks[depth]
        actual,_=p(native,state,mod,lengths,grid,model.wan.freqs,content['context'],
            content['memory'],source_present=False,text_length=7)
        expected=native(state,mod,lengths,grid,model.wan.freqs,content['context'],None)
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    checks['all_five_off_paths_equal_official_block']=True
    with torch.no_grad(),torch.autocast('cpu',dtype=torch.bfloat16):
        normal,_=model(noisy,sigma,content)
        off,_=model(noisy,sigma,content,mode='off')
        torch.testing.assert_close(normal,off,atol=0,rtol=0)
    checks['bf16_initial_equivalence']=True
    # Every private video/text projection is copied from its actual depth.
    for depth,physical in zip(model.injection_layers,model.physical_blocks):
        original=base.blocks[depth]
        for name,parameter in physical.temporal.attention.named_parameters():
            expected=dict(original.self_attn.named_parameters())[name]
            torch.testing.assert_close(parameter,expected,atol=0,rtol=0)
            assert parameter.data_ptr()!=expected.data_ptr()
        for name in ('q','k','v','o','norm_q','norm_k'):
            for sub,param in getattr(physical.reader,name).named_parameters():
                torch.testing.assert_close(param,dict(getattr(original.cross_attn,name).named_parameters())[sub],atol=0,rtol=0)
        assert not hasattr(physical,'native')
    checks['all_parameters_match_depth_0_7_14_21_28']=True
    # Temporal axial computation must equal explicit independent-position
    # attention with ORIGINAL full-video RoPE coordinates.
    block=model.physical_blocks[2];state=torch.randn(1,30,128);read=torch.randn_like(state)
    grid=torch.tensor([[5,2,3]]);shift=torch.randn_like(state)*.1;scale=torch.randn_like(state)*.1
    a=block.temporal.attention
    f=block.temporal.norm(state)*(1+scale)+shift
    q=a.norm_q(a.q(f)).reshape(1,30,4,32);k=a.norm_k(a.k(f)).reshape(1,30,4,32)
    q=module.rope_apply(q,grid,model.wan.freqs);k=module.rope_apply(k,grid,model.wan.freqs)
    v=a.v(f).reshape(1,30,4,32);expected=torch.empty_like(v)
    for spatial in range(6):
        indices=torch.arange(spatial,30,6)
        result=F.scaled_dot_product_attention(q[:,indices].transpose(1,2),k[:,indices].transpose(1,2),v[:,indices].transpose(1,2)).transpose(1,2)
        expected[:,indices]=result
    actual=block.temporal(state,read,grid,model.wan.freqs,shift,scale)
    torch.testing.assert_close(actual,a.o(expected.flatten(2)),rtol=1e-5,atol=1e-6)
    checks['temporal_geometry_and_native_rope_match_explicit_reference']=True
    # A nonzero native output bias must NOT leak into a zero semantic update.
    with torch.no_grad():
        model.wan.blocks[0].cross_attn.o.bias.fill_(.7)
    text_content=content['context'];p=model.physical_blocks[0];native=model.wan.blocks[0]
    delta=p.semantic_update(native,state,text_content,content['memory'],7)
    assert torch.count_nonzero(delta)==0
    with torch.no_grad():native.cross_attn.o.bias.copy_(base.blocks[0].cross_attn.o.bias)
    checks['zero_semantic_update_does_not_duplicate_native_output_bias']=True
    # Exercise real trained-like writes, not only zero-initialized equivalence.
    with torch.no_grad():
        model.enhancement.word_update.weight.normal_(std=.002)
        for p in model.physical_blocks:
            p.ffn_update.weight.normal_(std=.002)
            p.reader.local_query.weight.normal_(std=.002)
            p.reader.time_query.weight.normal_(std=.002)
            p.temporal.query_condition.weight.normal_(std=.002)
            p.temporal.key_condition.weight.normal_(std=.002)
            if p.semantic_enabled:p.semantic_value.weight.normal_(std=.002)
    model.set_phase(129)
    specimen=dict(latent=torch.randn_like(noisy),valid=torch.ones(4,6),text=caption)
    noise=torch.randn_like(noisy)
    total,terms=objective_terms(model,evidence,specimen,caption,sigma,noise,129)
    total.backward()
    required=['enhancement.seed','enhancement.word_update.weight']
    for i,p in enumerate(model.physical_blocks):
        required.extend(f'physical_blocks.{i}.{n}' for n in
            ['reader.q.weight','reader.k.weight','reader.v.weight','reader.o.weight',
             'reader.time_query.weight','local.conv.weight','temporal.attention.q.weight',
             'temporal.attention.k.weight','temporal.attention.v.weight','temporal.attention.o.weight',
             'temporal.query_condition.weight','temporal.key_condition.weight','condition.weight',
             'visual.weight','ffn_update.weight'])
        if p.semantic_enabled:required.append(f'physical_blocks.{i}.semantic_value.weight')
    named=dict(model.named_parameters())
    gradients={n:float(named[n].grad.norm()) if named[n].grad is not None else 0. for n in required}
    assert min(gradients.values())>0,gradients
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    checks['all_intended_generation_paths_receive_finite_gradients']=gradients
    checks['native_text_parameters_frozen']=not any(p.requires_grad for n,p in model.wan.named_parameters() if 'cross_attn' in n or 'text_embedding' in n)
    assert checks['native_text_parameters_frozen']
    # Backpropagation through activation checkpointing must match non-checkpoint.
    model.zero_grad(set_to_none=True);direct=copy.deepcopy(model)
    model.checkpointing=True
    a,_=objective_terms(model,evidence,specimen,caption,sigma,noise,129);a.backward()
    b,_=objective_terms(direct,evidence,specimen,caption,sigma,noise,129);b.backward()
    torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-7)
    count=0
    for name,parameter in model.named_parameters():
        other=dict(direct.named_parameters())[name]
        assert (parameter.grad is None)==(other.grad is None),name
        if parameter.grad is not None:
            torch.testing.assert_close(parameter.grad,other.grad,atol=2e-6,rtol=2e-4);count+=1
    checks['checkpointed_gradient_tensors_agree']=count
    # Reasoning-only is an ACTUAL generation task, not an auxiliary predictor.
    model.checkpointing=True;model.zero_grad(set_to_none=True)
    backward_micro(model,evidence,specimen,null_text,sigma,noise,129,1,caption_present=False)
    assert model.physical_blocks[0].reader.v.weight.grad.norm()>0
    assert model.physical_blocks[0].semantic_value.weight.grad.norm()>0
    assert all(p.grad is None for p in model.wan.parameters())
    checks['reasoning_only_generates_through_physical_execution']=True
    model.checkpointing=False
    draws=[conditioning_arm((i+.5)/1000,cfg) for i in range(1000)]
    checks['conditioning_percent']={a:draws.count(a)/10 for a in set(draws)}
    assert checks['conditioning_percent']==dict(joint_null=5.,reasoning_only=10.,joint_present=85.)
    # No negative-source data or score enters the production objective.
    assert 'weighted_read' not in terms and 'read_matching' not in terms
    checks['training_source_margin_removed']=True
    # Mixed-arm accumulation must preserve the ordinary arm's LoRA gradients;
    # reasoning-only must neither clear them nor add compensation gradients.
    model.zero_grad(set_to_none=True)
    backward_micro(model,evidence,specimen,caption,sigma,noise,129,4)
    before={n:p.grad.clone() for n,p in model.wan.named_parameters() if p.grad is not None}
    backward_micro(model,evidence,specimen,null_text,sigma,noise,129,4,caption_present=False)
    after=dict(model.wan.named_parameters())
    for n,g in before.items():torch.testing.assert_close(g,after[n].grad,rtol=0,atol=0)
    assert all(after[n].requires_grad for n in before)
    checks['reasoning_arm_preserves_accumulated_lora_gradients']=len(before)
    model.zero_grad(set_to_none=True);model.set_phase(128)
    backward_micro(model,null_evidence,specimen,null_text,sigma,noise,128,4,caption_present=False)
    assert all(p.grad is None for p in model.parameters())
    model.set_phase(129)
    checks['frozen_phase_joint_null_has_no_spurious_gradients']=True
    # Off modes remove only the named pathway, including conditioning effects
    # on both local query and local execution. Normal must respond after writes.
    content=model.prepare_content(evidence,caption)
    with torch.no_grad():
        normal,_=model(noisy,sigma,content)
        effects={}
        for mode in ('off','semantic_off','temporal_off','local_off'):
            modified,_=model(noisy,sigma,content,mode=mode)
            effects[mode]=float((normal-modified).square().mean())
        assert min(effects.values())>0,effects
    checks['all_requested_controls_have_live_execution_paths']=effects
    real=torch.randn(1,4,6,6,8);valid=torch.ones(6,8)
    static=real[:,:,:1].expand_as(real)
    tests=dict(exact=real,reverse=real.flip(2),stall=torch.cat((real[:,:,:3],real[:,:,2:3].expand(-1,-1,3,-1,-1)) ,2),
               spatial_swap=real.flip(-1))
    scores={name:float(process_loss(x,real,valid,cell=2)[0]) for name,x in tests.items()}
    scores['true_static']=float(process_loss(static,static,valid,cell=2)[0])
    assert abs(scores['exact'])<1e-6 and abs(scores['true_static'])<1e-6
    assert min(scores[n] for n in ('reverse','stall','spatial_swap'))>1e-5
    checks['anchored_process_synthetic_sensitivity_not_quality_proof']=scores
    # Strict save/restore, followed by the real two-arm Euler inference entry.
    record=dict(config=cfg,model=model.trainable_state(),constants=model.constants(),
        source_layers=list(model.injection_layers),lora_targets=model.video_lora_targets)
    with tempfile.TemporaryDirectory() as folder:
        path=Path(folder)/'test.pt';torch.save(record,path)
        restored=PhysicalModel(cfg,device='cpu',wan=copy.deepcopy(base),interface=interface)
        restored.restore_weights(torch.load(path,weights_only=False));restored.checkpointing=False
        policy=dict(steps=2,shift=5.,cfg=5.)
        first=sample_video(model,noisy,evidence,null_evidence,caption,null_text,policy)
        second=sample_video(restored,noisy,evidence,null_evidence,caption,null_text,policy)
        torch.testing.assert_close(first,second,atol=0,rtol=0)
    checks['checkpoint_roundtrip_two_arm_sampling_exact']=True
    # Exercise the PRODUCTION save() and the next AdamW update after resume.
    optimizer=torch.optim.AdamW(model.optim_groups(),betas=(.9,.999),eps=1e-8,foreach=False)
    optimizer.zero_grad(set_to_none=True)
    backward_micro(model,evidence,specimen,caption,sigma,noise,129,1)
    optimizer.step()
    with tempfile.TemporaryDirectory() as folder:
        run=Path(folder);save(model,optimizer,run,129,129*4)
        record=torch.load(run/'latest.pt',weights_only=False)
        restored=PhysicalModel(cfg,device='cpu',wan=copy.deepcopy(base),interface=interface)
        restored.restore_weights(record);restored.checkpointing=False;restored.set_phase(130)
        second=torch.optim.AdamW(restored.optim_groups(),betas=(.9,.999),eps=1e-8,foreach=False)
        second.load_state_dict(record['optimizer'])
        assert record['cursor']==record['update']*4
        for m,o in ((model,optimizer),(restored,second)):
            m.set_phase(130)
            for g in o.param_groups:g['lr']=cfg['train']['peak_lrs'][g['role']]*lr_multiplier(cfg,g['role'],130)
            o.zero_grad(set_to_none=True)
            backward_micro(m,evidence,specimen,caption,sigma,noise,130,1)
            o.step()
        other=dict(restored.named_parameters())
        for n in model.learned_names:
            torch.testing.assert_close(dict(model.named_parameters())[n],other[n],rtol=0,atol=0)
    checks['production_save_adamw_resume_next_update_exact']=True
    report['status']='passed'
    (ROOT/'reports/code_design_checks.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(status=report['status'],checks=len(checks),gradient_tensors=count,synthetic_process=scores)))


if __name__=='__main__':main()
