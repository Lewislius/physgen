"""Necessary mechanism/integration checks; not generation-quality evidence."""
import copy
from contextlib import ExitStack
import importlib
import json
from pathlib import Path
import sys
import types
from unittest.mock import patch

import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import bootstrap
from physical_content.architecture import PhysicalVideoModel
from physical_content.structural_route import patch_target
from physical_content.supervision import generation_loss
from physical_content.execution import (source_local_probabilities, video_encoding,
                                       relative_time_features, source_time_logits)


def small_wan():
    package=types.ModuleType('wan');package.__path__=['/home/liuzhirui/model/Wan2.2/wan'];package.__package__='wan'
    sys.modules.setdefault('wan',package)
    with patch.object(torch.cuda,'current_device',lambda:0):
        wan=importlib.import_module('wan.modules.model')
    wan.flash_attention=lambda q,k,v,**kw:F.scaled_dot_product_attention(
        q.transpose(1,2).float(),k.transpose(1,2).float(),v.transpose(1,2).float()).transpose(1,2)
    base=wan.WanModel(model_type='ti2v',dim=128,ffn_dim=256,num_heads=4,num_layers=30,
        text_len=12,text_dim=64,freq_dim=16,in_dim=4,out_dim=4,patch_size=(1,2,2)).eval()
    torch.nn.init.normal_(base.head.head.weight,std=.04)
    return base


def main():
    torch.set_num_threads(2);torch.manual_seed(6501)
    base=small_wan()
    model=PhysicalVideoModel(copy.deepcopy(base),dict(mean=torch.zeros(32),scale=torch.tensor(1.)),
        qwen_width=32,q_heads=4,query_chunk=11,checkpointing=True)
    evidence=dict(words=torch.randn(9,32),request_words=torch.randn(5,32),
                  native_condition=torch.randn(9,128),relations=['complete source'])
    empty=dict(evidence,relations=[])
    wrong=dict(evidence,words=torch.randn(7,32),native_condition=torch.randn(7,128),relations=['different source'])
    caption=torch.randn(1,7,64)
    real=torch.randn(1,4,5,6,10);noise=torch.randn_like(real);sigma=torch.tensor(.5)
    times=torch.arange(5,dtype=torch.float32)[None]/4
    valid=torch.ones(6,10);valid[0]=.3;valid[-1,0:2]=0
    target=patch_target(real,valid,base.patch_size)
    bad_target=patch_target(real.flip(2),valid,base.patch_size)
    noisy=(real+noise)/2
    checks={}
    time_features=relative_time_features(torch.arange(5,dtype=torch.float32)[None],4)[2:3]
    q_time=torch.tensor([[[[1.,0.,0.,0.]]]])
    words_time=torch.tensor([[[[1.,0.,0.,0.]],[[-1.,0.,0.,0.]]]])
    directed=source_time_logits(q_time,words_time,time_features)
    assert directed[0,0,0,1,0]<directed[0,0,0,3,0]
    assert directed[0,0,0,1,1]>directed[0,0,0,3,1]
    assert torch.count_nonzero(directed[:,:,:,2])==0
    translated=relative_time_features(3*torch.arange(5,dtype=torch.float32)[None]+19,4)[2:3]
    torch.testing.assert_close(time_features,translated,rtol=0,atol=0)
    checks['source_time_direction_uses_content_not_word_index']=True
    checks['same_time_has_no_directional_bias']=True
    for depth,site in zip(model.injection_layers,model.physical_blocks):
        native=base.blocks[depth]
        for name in ('q','k'):
            value=getattr(site.reader,name).weight
            torch.testing.assert_close(value,getattr(native.cross_attn,name).weight,rtol=0,atol=0)
            assert value.requires_grad
            assert value.data_ptr()!=getattr(model.wan.blocks[depth].cross_attn,name).weight.data_ptr()
        assert not site.reader.v.weight.requires_grad and not site.reader.o.weight.requires_grad
        if site.execution is not None:
            torch.testing.assert_close(site.execution.q.weight,native.self_attn.q.weight,rtol=0,atol=0)
            assert site.execution.q.weight.requires_grad
            assert not site.execution.v.weight.requires_grad
    assert not any(p.requires_grad for p in model.wan.parameters())
    assert model.injection_layers==(0,7,14,21,28) and model.execution_layers==(14,21,28)
    assert len({s.reader.q.weight.data_ptr() for s in model.physical_blocks})==5
    assert [depth for depth,site in zip(model.injection_layers,model.physical_blocks)
            if site.execution is not None and site.execution.time_condition is not None]==[14,21]
    checks['matching_native_depths_independent_qk_and_intentional_frozen_values']=True
    with torch.no_grad():
        content=model.prepare_content(evidence,caption,video_times=times)
        pred,extra=model(noisy,sigma,content,supervision=target)
        no_target,_=model(noisy,sigma,content)
        different_target,_=model(noisy,sigma,content,supervision=bad_target)
        off,_=model(noisy,sigma,content,mode='off')
        official=base([noisy[0]],sigma[None]*1000,[caption[0]],seq_len=75)[0][None]
        torch.testing.assert_close(pred,off,rtol=0,atol=0)
        torch.testing.assert_close(pred,no_target,rtol=0,atol=0)
        torch.testing.assert_close(pred,different_target,rtol=0,atol=0)
        torch.testing.assert_close(off,official,rtol=1e-6,atol=1e-6)
        checks['initial_official_max_error']=float((pred-official).abs().max())
        checks['target_never_enters_prediction']=True
        assert model.spatial_only_layers==(28,)
        assert bool((model.physical_blocks[-1].execution.offsets[:,0]==0).all())
        with patch.object(model.wan.blocks[28],'forward',wraps=model.wan.blocks[28].forward) as native28:
            model(noisy,sigma,content,mode='off')
            assert native28.call_count==1
        checks['depth28_physical_same_frame_native_retained']=True
        native_attention=base.blocks[0].cross_attn
        query=torch.randn(1,5,base.dim)
        extended=torch.cat((content['context'],evidence['native_condition'][None]),1)
        original_text=native_attention(query,content['context'],None)
        appended_text=native_attention(query,extended,None)
        assert extended.shape[1]>base.text_len
        assert (appended_text-original_text).norm()>0
        checks['frtc_supported_by_attention_but_not_native_equivalent_at_zero_route']={
            'context_length':extended.shape[1],
            'native_text_len':base.text_len,
            'output_change_norm':float((appended_text-original_text).norm())}

    named=dict(model.named_parameters())
    # The experimental appearance target remains disabled in the training
    # recipe. If explicitly probed, it must not label temporal interactions.
    with torch.no_grad(), ExitStack() as stack:
        spies=[stack.enter_context(patch.object(model.physical_blocks[i].execution,'forward',
                   wraps=model.physical_blocks[i].execution.forward)) for i in (2,3)]
        _,extra=model(noisy,sigma,model.prepare_content(evidence,caption,video_times=times),supervision=target)
        assert spies[0].call_args.args[7] is None and spies[1].call_args.args[7] is None
    checks['appearance_target_not_applied_to_temporal_attention']=True

    trainables=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(trainables,lr=1e-3,weight_decay=0)
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        content=model.prepare_content(evidence,caption,video_times=times)
        prediction,extra=model(noisy,sigma,content,supervision=target)
        generation,_=generation_loss(prediction,noise,real,valid,'t2v')
        # Match the proposed recipe: the experimental spatial target is off.
        generation.backward()
        torch.nn.utils.clip_grad_norm_(trainables,1.,error_if_nonfinite=True)
        optimizer.step()
    for native in model.wan.parameters():assert native.grad is None
    from audit_contract import required_gradient_names
    all_paths=required_gradient_names(model)
    for name in all_paths:
        assert named[name].grad is not None and named[name].grad.norm()>0,name
    checks['ordinary_fm_updates_backpropagate_and_leave_native_frozen']=True
    checks['generation_gradient_to_each_reasoning_site']={str(depth):{
        'query':float(site.reader.q.weight.grad.norm()),'key':float(site.reader.k.weight.grad.norm())}
        for depth,site in zip(model.injection_layers,model.physical_blocks)}
    with torch.no_grad():
        content=model.prepare_content(evidence,caption,video_times=times)
        own,extra=model(noisy,sigma,content,supervision=target)
        same,_=model(noisy,sigma,content,supervision=bad_target)
        torch.testing.assert_close(own,same,rtol=0,atol=0)
        absent,_=model(noisy,sigma,model.prepare_content(empty,caption,video_times=times))
        off,_=model(noisy,sigma,content,mode='off')
        torch.testing.assert_close(absent,off,rtol=0,atol=0)
        changed,_=model(noisy,sigma,model.prepare_content(wrong,caption,video_times=times))
        sensitivities={'changed_source':float((own-changed).norm())}
        wrong_memory=model.prepare_memory(wrong)
        layer_changes={}
        for depth,site in zip(model.injection_layers,model.physical_blocks):
            original_read=site.read
            def replacement(semantic,memory,grid,video_times,reader=original_read):
                return reader(semantic,wrong_memory,grid,video_times)
            with patch.object(site,'read',side_effect=replacement):
                alternative,_=model(noisy,sigma,content)
            layer_changes[str(depth)]=float((own-alternative).norm())
        assert min(layer_changes.values())>0
        checks['single_site_reasoning_change_reaches_prediction_not_quality_evidence']=layer_changes
        for mode in ('semantic_routing_off','local_execution_off'):
            alternative,_=model(noisy,sigma,content,mode=mode)
            sensitivities[mode]=float((own-alternative).norm())
        assert min(sensitivities.values())>0
        checks['source_and_execution_affect_output_not_quality_evidence']=sensitivities
        for site in model.physical_blocks:
            if site.execution is not None:site.execution.chunk=7
        chunked,other=model(noisy,sigma,content,supervision=target)
        torch.testing.assert_close(chunked,own,rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(other['route_structure'],extra['route_structure'],rtol=1e-6,atol=1e-7)
        checks['query_chunk_does_not_change_model_or_objective']=True
        clone=PhysicalVideoModel(copy.deepcopy(base),dict(mean=torch.zeros(32),scale=torch.tensor(1.)),
            qwen_width=32,q_heads=4,query_chunk=7,checkpointing=False)
        clone.load_state_dict(model.state_dict(),strict=True)
        restored,_=clone(noisy,sigma,clone.prepare_content(evidence,caption,video_times=times))
        torch.testing.assert_close(restored,chunked,rtol=0,atol=0)
        checks['state_dict_roundtrip']=True

    # Equal pooled source means need not imply equal executed local routes.
    a=torch.tensor([[[[.75,.25]]]]).log()
    source1=torch.tensor([1.,-3.]);source2=torch.tensor([2.,-6.])
    assert torch.allclose((a.exp()*source1).sum(-1),(a.exp()*source2).sum(-1))
    visual=torch.tensor([[[[1.,-.5,0.]]]])
    neighbor=torch.tensor([-1.,0.,1.])
    valid_neighbors=torch.ones(1,3,dtype=torch.bool)
    p1=source_local_probabilities(visual,(neighbor[:,None]*source1)[None,None,None],a,valid_neighbors)
    p2=source_local_probabilities(visual,(neighbor[:,None]*source2)[None,None,None],a,valid_neighbors)
    assert (p1-p2).abs().max()>1e-3
    perm=torch.tensor([1,0])
    p_perm=source_local_probabilities(visual,(neighbor[:,None]*source1[perm])[None,None,None],a[...,perm],valid_neighbors)
    torch.testing.assert_close(p1,p_perm)
    neutral=source_local_probabilities(visual,torch.zeros(1,1,1,3,2),a,valid_neighbors)
    torch.testing.assert_close(neutral,visual.softmax(-1))
    checks['word_routes_retain_information_lost_by_pooled_read']=float((p1-p2).abs().max())
    checks['word_permutation_and_source_neutral_algebra']=True
    state=torch.randn(1,75,128);grid=torch.tensor([[5,3,5]])
    torch.testing.assert_close(video_encoding(state,grid,times),video_encoding(state,grid,times*2+7))
    checks['relative_time_has_no_absolute_seconds_extrapolation']=True
    # Demonstrate proposal properties rather than assume them.
    scores=torch.randn(2,7);bias=torch.randn(2,7)
    torch.testing.assert_close((scores+bias).softmax(-1),(scores+bias-bias.mean(-1,keepdim=True)).softmax(-1))
    checks['row_centering_does_not_change_softmax']=True
    result=dict(status='core_cpu_checks_passed',evidence_scope='actual small official Wan; no quality/PC claim',
        checks=checks,remaining=['full-size GPU and real-data objective behavior',
                                'generated 40/60 and paired controls'])
    (ROOT/'reports/core_cpu_checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
