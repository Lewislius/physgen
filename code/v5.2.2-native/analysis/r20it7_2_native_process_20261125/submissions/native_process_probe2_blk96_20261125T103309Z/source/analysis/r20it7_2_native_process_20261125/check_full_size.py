"""Two discarded actual-model updates and process-direction calibration.

This does not release formal training or save model weights. It evaluates the
new objective on actual Wan errors, not just invented corruptions or shape
fixtures. Existing runs and withdrawn candidates are not touched.
"""
import argparse
import json
from pathlib import Path
import sys
import time
import types

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from analysis.r20it7_2_native_process_20261125.native_process_model import NativeProcessWan, loss
from analysis.r20it7_2_native_process_20261125.process_kernel import whole_video_process
from analysis.r20it7_2_native_process_20261125.sampling import sample
from experiments.physical_content_r20i7.physical_content.data import TrainingData, CachedReasoning
from experiments.physical_content_r20i7.physical_content.objectives import flow_task
from experiments.physical_content_r20i7.runtime import gpu_guard


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--describe', action='store_true')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    t = cfg['train']
    if cfg['version'] != NativeProcessWan.schema:
        raise ValueError('This probe is only for the new native/process candidate')
    if (t['max_updates'], t['unique_samples'], t['gradient_accumulation'], t['phase_boundary']) != (400,1600,4,200):
        raise ValueError('Use the original1600, batch4, 200+200 contract')
    if t['interface_updates'] != 0 or t['condition_probabilities'] != {'joint':.95,'joint_null':.05}:
        raise ValueError('All native/source adapters train jointly, with both CFG arms')
    if args.describe:
        print(json.dumps(dict(schema=NativeProcessWan.schema, discarded_updates=2,
            accumulation=4, original_samples=1600, formal_training=False,
            weights_saved=False, gradient_probes=[.1,.5], output=str(args.output))))
        return
    if args.output.exists():
        raise FileExistsError('Do not overwrite an earlier research result')
    gpu = gpu_guard()  # Wrong GPU rejected before any model load.
    torch.set_num_threads(4)
    torch.manual_seed(t['seed'])
    torch.cuda.manual_seed_all(t['seed'])
    if 'wan' not in sys.modules:
        package = types.ModuleType('wan')
        package.__path__ = [str(Path(cfg['paths']['wan_code'])/'wan')]
        sys.modules['wan'] = package
    from physgen_native.generator import load_wan
    native = load_wan(cfg, 'cuda')
    normalization = torch.load(cfg['paths']['interface_output'], map_location='cpu', weights_only=True)
    model = NativeProcessWan(native, normalization, source_width=cfg['model']['qwen_width'],
        sites=cfg['model']['injection_layers']).to('cuda').train()
    data, evidence = TrainingData(cfg), CachedReasoning(cfg)
    stored = torch.load(cfg['paths']['unconditional_text_cache'], map_location='cpu', weights_only=True, mmap=True)
    null_text = stored['null_text'].float().to('cuda')
    del stored
    named = dict(model.named_parameters())
    learned = [(n,p) for n,p in named.items() if p.requires_grad]
    if any(p.dtype != torch.float32 for _,p in learned):
        raise TypeError('Learned adapters must be stored in FP32')
    optimizer = torch.optim.AdamW([p for _,p in learned], lr=2e-5, weight_decay=.01, foreach=False)
    initial = data.get(0)
    noise = torch.randn_like(initial['latent'])
    task = flow_task(initial['latent'], noise, .5)
    with torch.no_grad(), torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        content = model.prepare_content({'relations':['']}, initial['text'], video_times=initial['times'])
        a = model(task.noisy, .5, content)
        length = int(torch.tensor([n//p for n,p in zip(task.noisy.shape[2:],native.patch_size)]).prod())
        b = native([task.noisy[0]],torch.full((1,length),500.,device='cuda'),[initial['text'][0]],length)[0][None]
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        native_error = float((a-b).abs().max())
    del a,b,content,task
    updates = []
    for step in (1,2):
        start=time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        metrics=[]
        for micro in range(4):
            row=data.get((step-1)*4+micro)
            is_null = step==2 and micro==3
            source=evidence.input(row,drop=is_null)
            sigma=(.1,.3,.5,.8)[micro]
            task=flow_task(row['latent'],torch.randn_like(row['latent']),sigma)
            with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                content=model.prepare_content(source,null_text if is_null else row['text'],video_times=row['times'])
                prediction=model(task.noisy,sigma,content)
                total,parts=loss(prediction,task,row['latent'],row['valid'],row['times'],
                    process_generator=torch.Generator(device='cuda').manual_seed(1000+step*4+micro))
            if not bool(torch.isfinite(total)):
                raise FloatingPointError('Nonfinite full-size loss')
            (total/4).backward()
            metrics.append({k:float(v.detach()) for k,v in parts.items()})
            del content,prediction,total,parts,row,source,task
        selected=[f'source_bridges.{i}.weight' for i in range(5)]
        selected += [f'wan.blocks.{d}.cross_attn.{n}' for d in model.sites for n in ('q.lora_b','v.lora_b','clock_query.weight')]
        selected += ['wan.blocks.0.self_attn.q.lora_b','wan.blocks.28.ffn.2.lora_b']
        gradients={}
        for name in selected:
            g=named[name].grad
            if g is None or not bool(torch.isfinite(g).all()) or not bool(g.norm()>0):
                raise ValueError('Missing/nonfinite actual gradient: '+name)
            gradients[name]=float(g.norm())
        norm=torch.nn.utils.clip_grad_norm_([p for _,p in learned],1.,error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        updates.append(dict(discarded_update=step,seconds=time.monotonic()-start,
            losses=metrics,gradients=gradients,unclipped_gradient_norm=float(norm)))
        print(f'Native/process architecture check {step}/2; {updates[-1]["seconds"]:.1f}s/update',flush=True)
    model.zero_grad(set_to_none=True)
    selected_names=['source_bridges.0.weight','source_bridges.4.weight',
        'wan.blocks.14.cross_attn.v.lora_b','wan.blocks.28.ffn.0.lora_b']
    selected=[named[n] for n in selected_names]
    calibration=[]
    for sigma in (.1,.5):
        task=flow_task(initial['latent'],noise,sigma)
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            content=model.prepare_content(evidence.input(initial),initial['text'],video_times=initial['times'])
            prediction=model(task.noisy,sigma,content)
            _,parts=loss(prediction,task,initial['latent'],initial['valid'],initial['times'],
                process_generator=torch.Generator(device='cuda').manual_seed(42))
        gg=torch.autograd.grad(parts['generation'],selected,retain_graph=True)
        pg=torch.autograd.grad(parts['weighted_process'],selected)
        by_name={}
        for name,g,p in zip(selected_names,gg,pg):
            if not bool(torch.isfinite(g).all() and torch.isfinite(p).all()):
                raise FloatingPointError('Nonfinite task gradient')
            ng,np=g.norm(),p.norm()
            by_name[name]=dict(generation_norm=float(ng),weighted_process_norm=float(np),
                ratio=float(np/ng) if ng>0 else None,
                cosine=float((g*p).sum()/(ng*np)) if ng*np>0 else None)
        # Same-support comparison on ACTUAL Wan errors, not mask-induced cosine.
        output_error=(prediction.detach()-task.target).requires_grad_()
        pk,pm=whole_video_process(initial['latent'],output_error,initial['valid'],initial['times'],sigma,
            generator=torch.Generator(device='cuda').manual_seed(42),return_matched_mse=True)
        gk=torch.autograd.grad(pk,output_error,retain_graph=True)[0]
        gm=torch.autograd.grad(pm,output_error)[0]
        calibration.append(dict(sigma=sigma,parameter_gradients=by_name,
            output_same_support_mse_cosine=float(torch.nn.functional.cosine_similarity(gk.flatten(),gm.flatten(),dim=0)),
            process_value=float(pk.detach())))
        del content,prediction,parts,task,gg,pg,gk,gm,output_error
    model.eval()
    with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        sampled=sample(model,noise,evidence.input(initial),evidence.input(initial,drop=True),
            initial['text'],null_text,dict(steps=2,shift=5.,cfg=5.),video_times=initial['times'])
    if sampled.shape!=initial['latent'].shape or not bool(torch.isfinite(sampled).all()):
        raise ValueError('Actual two-pass CUDA sampler failed')
    report=dict(status='full_size_native_process_check_passed',schema=model.schema,gpu=gpu,
        trainable_parameters=sum(p.numel() for _,p in learned),initial_empty_reasoning_native_error=native_error,
        updates=updates,gradient_calibration=calibration,peak_gib=torch.cuda.max_memory_allocated()/2**30,
        two_step_cuda_sampler_executed=True,weights_saved=False,formal_training_released=False,
        physical_quality_verified=False,reasoning_benefit_verified=False,benchmark_targets_verified=False)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('status','trainable_parameters','peak_gib','formal_training_released')},ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
