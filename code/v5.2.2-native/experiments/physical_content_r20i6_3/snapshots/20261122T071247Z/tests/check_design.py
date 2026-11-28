"""Critical math, real-Wan traversal, gradients, train arms and sampler checks."""
import copy,importlib,json,sys,tempfile,types
from pathlib import Path
from unittest.mock import patch
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import bootstrap
from physical_content.model import PhysicalModel
from physical_content.grounded_physics import local_attention_3d,routing_attention,split_heads
from physical_content.adaptation import NoiseSchedule,LatentDetailHead
from physical_content.objectives import objective_terms,backward_micro
from sampling import sample
from train import conditioning_arm,save


def main():
    torch.set_num_threads(2);torch.manual_seed(6322)
    package=types.ModuleType('wan');package.__path__=['/home/liuzhirui/model/Wan2.2/wan'];package.__package__='wan';sys.modules['wan']=package
    with patch.object(torch.cuda,'current_device',lambda:0):mod=importlib.import_module('wan.modules.model')
    def attention(q,k,v,**kw):
        return F.scaled_dot_product_attention(q.transpose(1,2).float(),k.transpose(1,2).float(),v.transpose(1,2).float(),scale=kw.get('softmax_scale')).transpose(1,2)
    mod.flash_attention=attention
    cfg=json.loads((ROOT/'configs/r20it6_3.json').read_text());cfg['model'].update(qwen_width=32,q_heads=4,q_tokens=5,local_query_batch=7,detail_hidden=8)
    cfg['loss']['state_cell']=2
    base=mod.WanModel(model_type='t2v',dim=128,ffn_dim=256,num_heads=4,num_layers=30,text_len=12,text_dim=64,freq_dim=16,in_dim=4,out_dim=4,patch_size=(1,2,2)).eval()
    torch.nn.init.normal_(base.head.head.weight,std=.04)
    with torch.no_grad():base.blocks[0].cross_attn.o.bias.fill_(.7)
    interface=dict(mean=torch.zeros(32),scale=torch.tensor(1.))
    model=PhysicalModel(cfg,'cpu',wan=copy.deepcopy(base),interface=interface);model.checkpointing=False
    evidence=dict(words=torch.randn(7,32),request_words=torch.randn(4,32),native_condition=torch.randn(7,128),relations=['physics'],caption='request')
    null=dict(evidence,relations=[''],caption='')
    text=torch.randn(1,7,64);nulltext=torch.randn(1,2,64)
    z=torch.randn(1,4,5,4,6);noise=torch.randn_like(z);times=torch.arange(5).float()[None]/6;sigma=torch.tensor(.5)
    content=model.prepare_content(evidence,text,video_times=times)
    specimen=dict(latent=z,valid=torch.ones(4,6),text=text,times=times)
    checks={}
    with torch.no_grad():
        a,_=model(z,sigma,content);b,_=model(z,sigma,content,mode='off')
        torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-5)
    checks['initial_complete_traversal_matches_native']=float((a-b).abs().max())
    for depth,p in zip(model.injection_layers,model.physical_blocks):
        native=model.wan.blocks[depth];orig=base.blocks[depth]
        for name in ('q','k','v','o','norm_q','norm_k'):
            for sub,value in getattr(p.reader,name).named_parameters():
                torch.testing.assert_close(value,dict(getattr(orig.cross_attn,name).named_parameters())[sub],rtol=0,atol=0)
        if p.execution_enabled:
            for name,value in p.temporal.attention.named_parameters():
                torch.testing.assert_close(value,dict(orig.self_attn.named_parameters())[name],rtol=0,atol=0)
            for name in ('q','k','v','o','norm_q','norm_k'):
                for sub,value in getattr(p.context_reader,name).named_parameters():
                    torch.testing.assert_close(value,dict(getattr(orig.cross_attn,name).named_parameters())[sub],rtol=0,atol=0)
                    assert value.data_ptr()!=dict(getattr(p.reader,name).named_parameters())[sub].data_ptr()
        state=torch.randn(1,30,128);e=torch.randn(1,30,6,128)*.1;length=torch.tensor([30]);grid=torch.tensor([[5,2,3]])
        actual,_=p(native,state,e,length,grid,model.wan.freqs,content['context'],content['memory'],source_present=False,text_length=7,video_times=times)
        expected=native(state,e,length,grid,model.wan.freqs,content['context'],None)
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    checks['copies_at_actual_0_7_14_21_28_and_off_matches_each_official_block']=True
    checks['native_output_bias_not_duplicated']=True
    owners={}
    for index,p in enumerate(model.physical_blocks):
        for name,value in p.named_parameters(remove_duplicate=False):
            assert value.data_ptr() not in owners,(index,name,owners.get(value.data_ptr()))
            owners[value.data_ptr()]=(index,name)
    checks['all_depths_and_two_read_stages_have_independent_parameters']=True
    schedule=NoiseSchedule()
    for s in (0.,.2,.5,.8,1.):assert schedule(torch.tensor(s))==1
    with torch.no_grad():schedule.coefficients.copy_(torch.tensor([.2,.3]))
    torch.testing.assert_close(torch.stack([schedule(torch.tensor(s)) for s in (0.,.5,1.)]),torch.tensor([1.1,.85,1.5]))
    checks['noise_schedule_identity_and_middle_end_basis']=True
    head=LatentDetailHead(4,8);input_video=torch.randn_like(z)
    torch.testing.assert_close(head(input_video,sigma),input_video,atol=0,rtol=0)
    head(input_video,sigma).square().mean().backward();assert head.out.weight.grad.norm()>0
    with torch.no_grad():head.out.weight.normal_(std=.01)
    changed=input_video.clone();changed[:,:,2]+=1
    output_delta=head(changed,sigma)-head(input_video,sigma)
    assert output_delta[:,:,:2].abs().max()==0 and output_delta[:,:,3:].abs().max()==0
    checks['unpacked_detail_initial_identity_live_gradient_and_no_frame_broadcast']=True
    # Independent explicit QK+B reference, including valid-word/padding policy.
    p=model.physical_blocks[0];a=model.wan.blocks[0].cross_attn;features=torch.randn(1,9,128);ctx=content['context'];read=torch.randn_like(features)
    with torch.no_grad():p.route_query.weight.normal_(std=.02)
    qr=p.route_query(read);kr=a.norm_k(p.route_key(ctx))
    actual=routing_attention(a,features,ctx,qr,kr,7)
    q=split_heads(a.norm_q(a.q(features)),4);k=split_heads(a.norm_k(a.k(ctx)),4);v=split_heads(a.v(ctx),4)
    bias=split_heads(qr,4)@split_heads(kr,4).transpose(-1,-2)
    bias[...,7:]=0
    weights=((q@k.transpose(-1,-2)+bias)/(32**.5)).softmax(-1)
    expected=a.o((weights@v).transpose(1,2).flatten(2))
    torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-5)
    with torch.no_grad():p.route_query.weight.zero_()
    checks['factorized_routing_matches_explicit_bias_native_values_and_scale']=True
    # The routing output is native at init BUT route_query must already learn.
    model.set_phase(129);total,_=objective_terms(model,evidence,specimen,text,sigma,noise,129);total.backward()
    assert model.physical_blocks[0].route_query.weight.grad.norm()>0
    assert model.physical_blocks[2].ffn_update.weight.grad.norm()>0
    assert model.physical_blocks[0].route_key.weight.grad.norm()==0
    checks['single_zero_projection_and_zero_output_have_live_initial_gradients']=True
    # Exact centered 3-D attention against independent dense geometry.
    grid=torch.tensor([[3,2,4]]);q=torch.randn(1,24,2,8,requires_grad=True);k=torch.randn_like(q,requires_grad=True);v=torch.randn_like(q,requires_grad=True)
    actual=local_attention_3d(q,k,v,grid,size=3,query_batch=5)
    coords=torch.tensor([(t,y,x) for t in range(3) for y in range(2) for x in range(4)])
    mask=(coords[:,None]-coords[None,:]).abs().amax(-1)<=1
    expected=F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),attn_mask=mask).transpose(1,2)
    torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-5)
    ag=torch.autograd.grad(actual.square().sum(),(q,k,v),retain_graph=True);bg=torch.autograd.grad(expected.square().sum(),(q,k,v))
    for a,b in zip(ag,bg):torch.testing.assert_close(a,b,atol=4e-6,rtol=2e-4)
    checks['true_3d_local_attention_and_gradients_match_dense_no_row_wrap']=True
    # Three actual optimization steps unlock read/context without fake trained weights.
    optim=torch.optim.AdamW(model.optim_groups(),betas=(.9,.999),foreach=False)
    for _ in range(3):
        optim.zero_grad(set_to_none=True);backward_micro(model,evidence,specimen,text,sigma,noise,129,1);optim.step()
    named=dict(model.named_parameters());required=['enhancement.seed','enhancement.word_update.weight',
        'detail_head.conv1.weight','detail_head.conv2.weight','detail_head.out.weight','detail_head.schedule.coefficients']
    for i,p in enumerate(model.physical_blocks):
        parts=['reader.q.weight','reader.k.weight','reader.v.weight','reader.o.weight','reader.time_query.weight',
               'local.conv.weight','schedule.coefficients']
        parts+=['route_query.weight','route_key.weight'] if p.routing_enabled else ['ffn_update.weight','condition.weight','visual.weight','temporal.query_condition.weight','temporal.key_condition.weight','temporal.attention.v.weight']
        if p.execution_enabled:
            parts+=['context_reader.q.weight','context_reader.k.weight','context_reader.v.weight',
                    'context_reader.o.weight','context_reader.context_query.weight','context_reader.time_query.weight']
        required.extend(f'physical_blocks.{i}.'+s for s in parts)
    grads={n:float(named[n].grad.norm()) if named[n].grad is not None else 0. for n in required}
    assert min(grads.values())>0,grads
    checks['all_new_paths_get_generation_objective_gradients_after_real_updates']=grads
    model.zero_grad(set_to_none=True)
    _,terms=objective_terms(model,evidence,specimen,text,sigma,noise,129)
    probes=['enhancement.word_update.weight','physical_blocks.2.context_reader.context_query.weight',
            'physical_blocks.2.context_reader.v.weight','physical_blocks.2.temporal.attention.v.weight',
            'physical_blocks.2.ffn_update.weight']
    generation_gradients=torch.autograd.grad(terms['generation'],[named[n] for n in probes])
    assert all(g.norm()>0 for g in generation_gradients)
    checks['actual_generation_gradient_reaches_contextual_source_reading']={n:float(g.norm()) for n,g in zip(probes,generation_gradients)}
    # Check stage inputs by hooks rather than reimplementing the forward:
    # copied visual context receives the very same depth input as native norm1,
    # and every native FFN executes once, even with physical operands enabled.
    native_inputs={};context_inputs={};ffn_calls={i:0 for i in range(30)};hooks=[]
    def capture(target,key):
        def hook(module,args):target[key]=args[0].detach().clone()
        return hook
    def count(key):
        def hook(module,args):ffn_calls[key]+=1
        return hook
    for depth,native in enumerate(model.wan.blocks):
        hooks.append(native.ffn.register_forward_pre_hook(count(depth)))
        if depth in model.execution_layers:hooks.append(native.norm1.register_forward_pre_hook(capture(native_inputs,depth)))
    for depth,p in zip(model.injection_layers,model.physical_blocks):
        if p.execution_enabled:hooks.append(p.temporal.norm.register_forward_pre_hook(capture(context_inputs,depth)))
    with torch.no_grad():model(z,sigma,model.prepare_content(evidence,text,video_times=times))
    for hook in hooks:hook.remove()
    assert set(ffn_calls.values())=={1}
    for depth in model.execution_layers:torch.testing.assert_close(native_inputs[depth],context_inputs[depth],atol=0,rtol=0)
    checks['actual_depth_context_input_and_one_native_ffn_call']=True
    torch.testing.assert_close(terms['generation'],.8*terms['fm']+.2*terms['tail'],atol=0,rtol=0)
    assert not {'order','weighted_order','endpoint'}&set(terms)
    checks['requested_two_loss_groups_without_order_or_endpoint']=True
    # Independent checkpointed/noncheckpointed gradients through global and 3-D paths.
    model.zero_grad(set_to_none=True);direct=copy.deepcopy(model);model.checkpointing=True
    a,_=objective_terms(model,evidence,specimen,text,sigma,noise,129);a.backward()
    b,_=objective_terms(direct,evidence,specimen,text,sigma,noise,129);b.backward()
    torch.testing.assert_close(a,b,atol=1e-7,rtol=1e-6)
    matched=0
    for name,p in model.named_parameters():
        other=dict(direct.named_parameters())[name]
        assert (p.grad is None)==(other.grad is None),name
        if p.grad is not None:torch.testing.assert_close(p.grad,other.grad,atol=3e-6,rtol=3e-4);matched+=1
    checks['checkpointed_gradient_tensors_agree']=matched
    model.checkpointing=False;model.zero_grad(set_to_none=True)
    backward_micro(model,null,specimen,text,sigma,noise,129,1,physical_present=False)
    assert all(p.grad is None for n,p in model.named_parameters() if n.startswith(('enhancement.','physical_blocks.')))
    assert any(p.grad is not None and p.grad.norm()>0 for p in model.wan.parameters())
    assert model.detail_head.out.weight.grad.norm()>0
    counts={a:sum(conditioning_arm((i+.5)/1000,cfg)==a for i in range(1000)) for a in ('joint_present','text_only','joint_null')}
    assert counts==dict(joint_present=850,text_only=100,joint_null=50)
    checks['85_10_5_text_only_trains_backbone_and_image_detail_not_physics']=counts
    # Generation already covers full latent error: x0 error == sigma^2 FM error.
    prediction=torch.randn_like(z);noisy=(1-sigma)*z+sigma*noise
    torch.testing.assert_close((noisy-sigma*prediction-z).square(),sigma.square()*(prediction-(noise-z)).square(),atol=2e-6,rtol=2e-5)
    checks['direct_clean_mse_is_not_an_independent_full_rank_objective']=True
    # Production checkpoint serialization and inference; separate guidance with
    # equal text/physics scales MUST reduce to ordinary joint CFG.
    with tempfile.TemporaryDirectory() as folder:
        save(model,optim,Path(folder),129,516)
        saved=torch.load(Path(folder)/'latest.pt',weights_only=False)
        restored=PhysicalModel(cfg,'cpu',wan=copy.deepcopy(base),interface=interface);restored.restore_weights(saved);restored.checkpointing=False
        policy=dict(steps=2,shift=5.,cfg=5.,fps=24)
        a=sample(model,noise,evidence,null,text,nulltext,policy)
        b=sample(restored,noise,evidence,null,text,nulltext,policy)
        torch.testing.assert_close(a,b,atol=0,rtol=0)
        c=sample(restored,noise,evidence,null,text,nulltext,dict(policy,guidance='separate',physics_cfg=5.))
        torch.testing.assert_close(b,c,atol=0,rtol=0)
        # Distinct scales still execute the actual three-arm formula.
        one=dict(policy,steps=1,guidance='separate',physics_cfg=2.)
        actual=sample(restored,noise,evidence,null,text,nulltext,one)
        with torch.no_grad():
            times1=torch.arange(noise.shape[2]).float()[None]*4/one['fps']
            contents=[restored.prepare_content(e,t,physical_present=p,video_times=times1)
                for e,t,p in ((null,nulltext,False),(null,text,False),(evidence,text,True))]
            vu,vt,vp=[restored(noise,torch.tensor(1.),c)[0] for c in contents]
            expected=noise-(vu+5*(vt-vu)+2*(vp-vt))
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    checks['production_checkpoint_roundtrip_and_correct_guidance_identity']=True
    with torch.no_grad():
        content=model.prepare_content(evidence,text,video_times=times)
        normal,_=model(z,sigma,content)
        effects={mode:float((model(z,sigma,content,mode=mode)[0]-normal).square().mean()) for mode in ('off','routing_off','execution_off','local_features_off','content_context_off','context_read_off','schedule_off','detail_off')}
        assert min(effects.values())>0
    checks['controls_have_executed_paths']=effects
    report=dict(status='passed',revision=cfg['version'],base_model='Wan2.2-TI2V-5B',test_scope='Reduced-size actual Wan2.2 modules, CPU math and autograd',full_size_gpu_verified=False,quality_improvement_proven=False,weights_saved=False,checks=checks)
    (ROOT/'reports/code_design_checks.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(status='passed',checks=list(checks),count=len(checks))))

if __name__=='__main__':main()
