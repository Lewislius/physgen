"""Disposable full-size check on the final training device; no saved weights.

Exercises updates1/2 and the joint-phase settings201/202. The skipped updates
are not executed or claimed: four actual discarded updates; microbatch count
comes from the current configuration's accumulation count.
"""
import argparse
import json
import math
from pathlib import Path
import random
import sys
import time
import traceback
import torch

SOURCE_ROOT=Path(__file__).resolve().parents[2]
PROJECT=Path('/home/liuzhirui/Project/physGen/code/v5.2.2-native')
sys.path[:0]=[str(SOURCE_ROOT),str(PROJECT)]
from experiments.physical_content_r20i7.physical_content.model import PhysicalModel
from experiments.physical_content_r20i7.physical_content.data import TrainingData,CachedReasoning
from experiments.physical_content_r20i7.physical_content.objectives import flow_task
from experiments.physical_content_r20i7.physical_content.source_response import token_noise_levels
from experiments.physical_content_r20i7.physical_content.training import TrainingSession
from experiments.physical_content_r20i7.runtime import gpu_guard, RESOURCE_POOL


def check_initialization(model):
    assert tuple(model.injection_layers)==(0,7,14,21,28)
    assert (model.wan.dim,model.wan.ffn_dim,len(model.wan.blocks),model.wan.in_dim)==(3072,14336,30,48)
    storage=[]
    for depth,physical in zip(model.injection_layers,model.physical_blocks):
        native=model.wan.blocks[depth]
        for name in ('q','k','norm_q','norm_k'):
            copied,original=getattr(physical,name),getattr(native.cross_attn,name)
            for key,value in copied.state_dict().items():
                assert torch.equal(value,original.state_dict()[key].float()),(depth,name,key)
            assert all(p.requires_grad and p.dtype==torch.float32 for p in copied.parameters())
        for name in ('v','o'):
            copied,original=getattr(physical,name),getattr(native.cross_attn,name)
            assert torch.equal(copied.weight,original.weight.float()),(depth,name)
            assert copied.weight.data_ptr()!=original.weight.data_ptr()
            assert copied.bias is None and not copied.weight.requires_grad
        assert all(torch.equal(value,native.norm3.state_dict()[key].float())
                   for key,value in physical.query_norm.state_dict().items())
        assert not hasattr(physical,'source_gain')
        storage.extend(p.data_ptr() for p in physical.parameters())
    assert len(storage)==len(set(storage))
    assert len(model.enhancement.kv.value_updates)==len(model.injection_layers)
    assert len({p.weight.data_ptr() for p in model.enhancement.kv.value_updates})==len(model.injection_layers)
    assert all(int(torch.count_nonzero(p.weight))==0 for p in model.enhancement.kv.value_updates)
    assert not any(p.requires_grad for n,p in model.wan.named_parameters() if '.cross_attn.' in n)


def required_gradients(model):
    names=['enhancement.kv.key_update.weight',
           'enhancement.blocks.0.q.weight','enhancement.blocks.1.q.weight',
           'wan.blocks.14.ffn.0.lora_b','wan.blocks.14.ffn.2.lora_b']
    for index in range(len(model.physical_blocks)):
        names.append(f'enhancement.kv.value_updates.{index}.weight')
        names.extend(f'physical_blocks.{index}.{part}.weight'
                     for part in ('q','k','time_query','content_decoder'))
    return names


def run(cfg, report, output):
    gpu=gpu_guard()  # Before loading any foundation.
    report['gpu']=gpu
    print(json.dumps(dict(stage='loading_official_Wan',gpu=gpu,formal_training=False)),flush=True)
    torch.set_num_threads(4)
    torch.manual_seed(cfg['train']['seed'])
    torch.cuda.manual_seed_all(cfg['train']['seed'])
    random.seed(cfg['train']['seed'])
    model=PhysicalModel(cfg).train()
    check_initialization(model)
    # Guard the actual CUDA source path against gradients that survive a cast
    # while a small content increment disappears from the forward values.
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        physical=model.physical_blocks[0]
        query=torch.zeros(1,1,model.wan.dim,device='cuda')
        keys=torch.zeros(1,2,model.wan.dim,device='cuda')
        values=torch.ones_like(keys)
        logp,projected=physical.read(query,(keys,values))
        read=physical.read_content(logp,projected)
        changed_logp,changed_projected=physical.read(query,(keys,values+2e-4))
        changed_read=physical.read_content(changed_logp,changed_projected)
        if read.dtype!=torch.float32 or torch.equal(read,changed_read):
            raise ValueError('Small source increment vanished in the actual CUDA read')
        report['small_source_read_change']=float((changed_read-read).abs().max())
        report['cuda_source_read_dtype']=str(read.dtype)
    del query,keys,values,logp,projected,read,changed_logp,changed_projected,changed_read
    model.set_phase(1)
    data=TrainingData(cfg)
    evidence=CachedReasoning(cfg)
    report['source_layers']=list(model.injection_layers)
    report['learned_parameters']=sum(p.numel() for n,p in model.named_parameters() if n in set(model.learned_names))
    print(json.dumps(dict(stage='same_depth_initialization_passed',
        learned_parameters=report['learned_parameters'],source_layers=report['source_layers'])),flush=True)
    sample=data.get(0)
    if tuple(sample['latent'].shape)!=(1,48,21,30,52):
        raise ValueError('Full-size check requires the actual complete81-frame480x832 latent')
    report['full_video_shape']=list(sample['latent'].shape)
    condition=evidence.input(sample)
    task=flow_task(sample['latent'],torch.randn_like(sample['latent']),.5,'uniform')
    geometry=tuple(s//p for s,p in zip(task.noisy.shape[2:],model.wan.patch_size))
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        content=model.prepare_content(condition,sample['text'],video_times=sample['times'])
        actual=model(task.noisy,task.frame_sigma,content)
        position=token_noise_levels(task.frame_sigma,*geometry[1:])[None]*1000
        native=model.wan([task.noisy[0]],position,[sample['text'][0]],math.prod(geometry))[0][None]
        error=float((actual-native).abs().max())
        torch.testing.assert_close(actual,native,rtol=0,atol=0)
    report['initial_public_native_max_error']=error
    del sample,condition,task,content,actual,native
    torch.cuda.empty_cache()
    session=TrainingSession(model,data,evidence)
    records=[]
    boundary=cfg['train']['interface_updates']
    for update in (1,2,boundary+1,boundary+2):
        # Only the phase setting/data cursor jumps. No weight or optimizer
        # history is invented for updates3..200.
        session.completed=update-1
        session.cursor=(update-1)*cfg['train']['gradient_accumulation']
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        started=time.monotonic()
        row=session.step(audit_source_gradient=update in (1,boundary+1))
        if update==1:
            gradients=[p.weight.grad for p in model.enhancement.kv.value_updates]
            if any(g is None or not bool(torch.isfinite(g).all()) or not bool(g.norm()>0) for g in gradients):
                raise ValueError('Each depth execution value must learn from the first full-size update')
            report['qwen_value_first_update_combined_gradients']=[float(g.norm()) for g in gradients]
            if not all(math.isfinite(row[k]) and row[k]>0 for k in
                       ('audited_generation_value_gradient','audited_source_value_gradient','audited_source_gradient_ratio')):
                raise ValueError('Generation and source recovery must independently train the executed Qwen value')
        torch.cuda.synchronize()
        row['seconds']=time.monotonic()-started
        row['peak_gib']=torch.cuda.max_memory_allocated()/2**30
        if not all(math.isfinite(row[key]) for key in ('fm','tail','source_cycle','weighted_source_cycle','total')):
            raise ValueError('Non-finite full-size objective')
        records.append(row)
        report['iterations']=records
        output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
        print(json.dumps(dict(stage='discarded_update',phase_setting=update,
            actual_updates_executed=len(records),seconds=row['seconds'],peak_gib=row['peak_gib'],
            source_cycle=row['source_cycle'],weighted_source_cycle=row['weighted_source_cycle'])),flush=True)
    named=dict(model.named_parameters())
    norms={name:float(named[name].grad.float().norm()) if named[name].grad is not None else 0.
           for name in required_gradients(model)}
    if not all(math.isfinite(v) and v>0 for v in norms.values()):
        raise ValueError(f'Intended gradients missing: {[name for name,v in norms.items() if not math.isfinite(v) or v<=0]}')
    # Check provenance after the value bridge has actually learned, not at its
    # zero initialization where a caption bypass would be invisible.
    if not all(bool(p.weight.detach().abs().sum()>0) for p in model.enhancement.kv.value_updates):
        raise ValueError('A depth-specific value bridge did not update')
    sample=data.get(session.cursor-1)
    source=evidence.input(sample)
    replaced_request=dict(source,request_words=torch.zeros_like(source['request_words']))
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        own=model.enhancement(source)
        changed=model.enhancement(replaced_request)
    if not all(torch.equal(a,b) for a,b in zip((own[0],*own[1]),(changed[0],*changed[1]))):
        raise ValueError('Target request values still enter the physical memory')
    report['physical_memory_request_value_bypass']=False
    del sample,source,replaced_request,own,changed
    # After actual updates, verify complete source replacement reaches the
    # full-size predictor. This is a numerical contract, not a claim of better
    # physics under the correct condition after four disposable updates.
    from experiments.physical_content_r20i7.sampling import swap_reasoning
    sample=data.get(len(data)-1)
    donor_sample=data.get(len(data)-2)
    source=evidence.input(sample)
    donor=evidence.input(donor_sample)
    task=flow_task(sample['latent'],torch.randn_like(sample['latent']),.5,'uniform')
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        own=model.prepare_content(source,sample['text'],video_times=sample['times'])
        swapped=model.prepare_content(swap_reasoning(source,donor),sample['text'],video_times=sample['times'])
        timings={}
        for name,condition,mode in (('joint',own,'normal'),('swapped',swapped,'normal'),
                                     ('native_only',own,'off')):
            torch.cuda.synchronize()
            begin=time.monotonic()
            prediction=model(task.noisy,task.frame_sigma,condition,mode=mode)
            torch.cuda.synchronize()
            timings[name]=time.monotonic()-begin
            if name=='joint':
                own_prediction=prediction
            elif name=='swapped':
                swapped_prediction=prediction
        report['inference_full_forward_seconds']=timings
        del prediction
    change=(own_prediction-swapped_prediction).float()
    report['full_prediction_source_change_max']=float(change.abs().max())
    report['full_prediction_source_change_rms']=float(change.square().mean().sqrt())
    if not bool(torch.isfinite(change).all()) or not bool(change.abs().max()>0):
        raise ValueError('Learned source changes did not reach the actual full-size prediction')
    report['source_change_scope']='Numerical effect only; no correct-reasoning quality claim'
    del sample,donor_sample,source,donor,task,own,swapped,own_prediction,swapped_prediction,change
    seen={row['task'] for iteration in records for row in iteration['examples']}
    expected_tasks={name for name,probability in cfg['train']['task_probabilities'].items() if probability>0}
    if seen!=expected_tasks:
        raise ValueError('Disposable inputs disagree with the enabled full-video training tasks')
    report.update(status='passed',gradients=norms,
        peak_gib=max(row['peak_gib'] for row in records),actual_updates_executed=4,
        actual_microbatches=sum(len(row['examples']) for row in records))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--describe',action='store_true')
    args=parser.parse_args()
    cfg=json.loads(args.config.read_text())
    report=dict(status='not_started',scope='disposable full-size execution, not trained quality evidence',
        config=cfg,source_root=str(SOURCE_ROOT),formal_training=False,weights_saved=False,
        quality_improvement_proven=False,
        untested=['learned correct-reasoning benefit','generated video quality and physical process',
                  'PC/SA/Joint on40/60/16 and600/HARD180'])
    if args.describe:
        print(json.dumps(dict(source_root=str(SOURCE_ROOT),source_layers=cfg['model']['injection_layers'],
            phase_settings=[1,2,cfg['train']['interface_updates']+1,cfg['train']['interface_updates']+2],
            discarded_updates=4,microbatches=4*cfg['train']['gradient_accumulation'],
            training_tasks=cfg['train']['task_probabilities'],
            resource_pool=RESOURCE_POOL,actual_gpu='RTX6000 Blackwell >=90 GiB',weights_saved=False,formal_training=False)))
        return
    args.output.parent.mkdir(parents=True,exist_ok=True)
    report['status']='running'
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    try:
        run(cfg,report,args.output)
    except Exception as error:
        report.update(status='failed',error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc())
        raise
    finally:
        args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({key:report[key] for key in ('status','gpu','peak_gib','actual_updates_executed',
        'actual_microbatches','initial_public_native_max_error','weights_saved','formal_training')}),flush=True)


if __name__=='__main__':
    main()
