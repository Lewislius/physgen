"""Four discarded updates of the NEW joint architecture, not formal training.

Checks original full-video caches, actual mixed precision, five context sites,
joint-generation gradients and relative task gradients. Never releases a run.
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
sys.path[:0] = [str(HERE), str(ROOT)]
from joint_model import JointRelationWan
from joint_objectives import RelationCodec, joint_task, objective
from joint_sampling import relation_noise_for, sample_joint
from experiments.physical_content_r20i7.physical_content.data import TrainingData, CachedReasoning
from experiments.physical_content_r20i7.runtime import gpu_guard


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--statistics', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--describe', action='store_true')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    t = cfg['train']
    if cfg['version'] != JointRelationWan.schema or t.get('interface_updates') != 0 or t.get('joint_adaptation_from_update') != 1:
        raise ValueError('Use the new joint architecture config; never relabel the old FFN candidate')
    if (t['max_updates'], t['unique_samples'], t['gradient_accumulation']) != (400,1600,4):
        raise ValueError('The user requested original1600, batch4, 200+200')
    if tuple(cfg['model']['injection_layers']) != (0,7,14,21,28):
        raise ValueError('Use actual intended backbone depths')
    if cfg['train']['condition_probabilities'] != {'joint':.95,'joint_null':.05}:
        raise ValueError('The proposed formal recipe covers both two-pass CFG arms')
    if (cfg['loss']['generation'] != {'fm_weight':.8,'spatial_detail_weight':.2,'detail_metric':'signed_spatial_haar'}
            or cfg['loss']['relation_fm']['weight'] != .1
            or cfg['loss']['output_process'] != {'weight':.1,'normalization':'analytic_sigma_limit','confidence_weight':'(1-sigma)^2'}):
        raise ValueError('The preliminary probe weights/formulas must match the declared config')
    statistics = torch.load(args.statistics, map_location='cpu', weights_only=True)
    if statistics['sample_sequence'] != cfg['train']['sample_sequence']:
        raise ValueError('Relation statistics must use the same original training subset')
    if args.describe:
        print(json.dumps(dict(architecture=JointRelationWan.schema, updates=4,
            label_settings=[1,2,201,202], accumulation=4, original_samples=1600,
            relation_channels=len(statistics['offsets']), all_adapters_train_from_update1=True,
            weights_saved=False, formal_training=False, relation_weight_probe=.1,
            process_weight_probe=.1, output=str(args.output))))
        return
    if args.output.exists():
        raise FileExistsError('Preserve prior check evidence')
    gpu = gpu_guard()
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
    model = JointRelationWan(native, normalization, len(statistics['offsets']),
        source_width=cfg['model']['qwen_width'], sites=cfg['model']['injection_layers']).to('cuda').train()
    codec = RelationCodec(statistics['offsets'], statistics['mean'], statistics['scale']).to('cuda')
    data, evidence = TrainingData(cfg), CachedReasoning(cfg)
    stored_null = torch.load(cfg['paths']['unconditional_text_cache'],map_location='cpu',weights_only=True,mmap=True)
    null_text = stored_null['null_text'].float().to('cuda')
    del stored_null
    named = dict(model.named_parameters())
    learned = [(name,p) for name,p in named.items() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        {'params':[p for n,p in learned if n.startswith('wan.')], 'lr':2e-5},
        {'params':[p for n,p in learned if n.startswith('source_bridges.')], 'lr':2e-5},
        {'params':[p for n,p in learned if not n.startswith(('wan.','source_bridges.'))], 'lr':1e-4},
    ], weight_decay=.01)
    first = data.get(0)
    initial_noise = torch.randn_like(first['latent'])
    rn = relation_noise_for(initial_noise, len(codec.offsets), 42)
    initial = joint_task(first['latent'], initial_noise, rn, .5, first['valid'], codec)
    with torch.no_grad(), torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        content = model.prepare_content({'relations':['']}, first['text'], video_times=first['times'])
        a,_ = model(initial.video_noisy,initial.relation_noisy,.5,content,relation_valid=initial.weights>0)
        geometry = tuple(n//p for n,p in zip(initial.video_noisy.shape[2:],native.patch_size))
        length = geometry[0]*geometry[1]*geometry[2]
        b = native([initial.video_noisy[0]],torch.full((1,length),500.,device='cuda'),
                   [first['text'][0]],length)[0][None].float()
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        initial_native_error=float((a-b).abs().max())
    del a,b,content,initial
    records=[]
    for setting in (1,2,201,202):
        start=time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        losses=[]
        for micro in range(4):
            row=data.get((setting-1)*4+micro)
            # One explicit null fixture tests that path; this four-update check
            # is not an alternative formal sampling distribution.
            is_null=(setting==2 and micro==3)
            source=evidence.input(row,drop=is_null)
            nz=torch.randn_like(row['latent'])
            nr=relation_noise_for(nz,len(codec.offsets),setting*4+micro)
            sigma=(.1,.3,.5,.8)[micro]
            task=joint_task(row['latent'],nz,nr,sigma,row['valid'],codec)
            with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                content=model.prepare_content(source,null_text if is_null else row['text'],video_times=row['times'])
                pv,pr=model(task.video_noisy,task.relation_noisy,task.sigma,content,relation_valid=task.weights>0)
                loss,parts=objective(pv,pr,task,row['latent'],row['valid'],codec,
                    relation_weight=.1,process_weight=.1)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError('Nonfinite full-size joint objective')
            (loss/4).backward()
            losses.append({k:float(v.detach()) for k,v in parts.items()})
            del content,pv,pr,task,loss,parts,row,source,nz,nr
        chosen=['relation_input.weight','relation_head.head.weight','clock_input.weight',
                'wan.blocks.0.ffn.0.lora_b','wan.blocks.28.ffn.2.lora_b']
        chosen += [f'source_bridges.{i}.weight' for i in range(5)]
        gradients={}
        for name in chosen:
            gradient=named[name].grad
            if gradient is None or not bool(torch.isfinite(gradient).all()) or not bool(gradient.norm()>0):
                raise ValueError(f'Missing/nonfinite/inactive actual gradient: {name}')
            gradients[name]=float(gradient.norm())
        norm=torch.nn.utils.clip_grad_norm_([p for _,p in learned],1.,error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        records.append(dict(label_setting=setting,actual_discarded_update=len(records)+1,
            seconds=time.monotonic()-start,losses=losses,gradients=gradients,unclipped_gradient_norm=float(norm)))
        print(f'Joint architecture check {len(records)}/4, {records[-1]["seconds"]:.1f}s/update',flush=True)
    model.zero_grad(set_to_none=True)
    selected_names=['source_bridges.0.weight','source_bridges.4.weight',
                    'wan.blocks.14.ffn.0.lora_b','wan.blocks.28.self_attn.q.lora_b']
    selected=[named[n] for n in selected_names]
    calibration=[]
    for sigma in (.1,.5,.9):
        task=joint_task(first['latent'],initial_noise,rn,sigma,first['valid'],codec)
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            content=model.prepare_content(evidence.input(first),first['text'],video_times=first['times'])
            pv,pr=model(task.video_noisy,task.relation_noisy,task.sigma,content,relation_valid=task.weights>0)
            _,parts=objective(pv,pr,task,first['latent'],first['valid'],codec,
                relation_weight=.1,process_weight=.1)
        component_gradients={}
        keys=('generation','weighted_relation','weighted_process')
        for i,key in enumerate(keys):
            component_gradients[key]=torch.autograd.grad(parts[key],selected,retain_graph=i<len(keys)-1)
        values={}
        for j,name in enumerate(selected_names):
            g=component_gradients['generation'][j].float()
            values[name]={}
            for key in keys:
                p=component_gradients[key][j].float()
                if not bool(torch.isfinite(p).all()):
                    raise FloatingPointError(f'Nonfinite task gradient: {name}/{key}')
                ng,np=g.norm(),p.norm()
                values[name][key]=dict(norm=float(np),ratio_to_generation=float(np/ng) if ng>0 else None,
                    cosine_to_generation=float((g*p).sum()/(ng*np)) if ng*np>0 else None)
        calibration.append(dict(sigma=sigma,gradients=values))
        del content,task,pv,pr,parts,component_gradients
    # Exercise the actual CUDA two-pass joint sampler, without decoding or
    # scoring these two-step, untrained check outputs as benchmark videos.
    model.eval()
    with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        sampled_video,sampled_relation=sample_joint(model,initial_noise,rn,evidence.input(first),
            evidence.input(first,drop=True),first['text'],null_text,dict(steps=2,shift=5.,cfg=5.),
            video_times=first['times'],relation_valid=codec.weights(first['latent'].shape,first['valid'])>0)
    if (sampled_video.shape!=first['latent'].shape or sampled_relation.shape!=rn.shape
            or not bool(torch.isfinite(sampled_video).all() and torch.isfinite(sampled_relation).all())):
        raise ValueError('The actual mixed-precision joint sampler is invalid')
    report=dict(status='new_joint_architecture_full_size_check_passed',schema=model.schema,
        gpu=gpu,config=cfg,initial_empty_reasoning_native_error=initial_native_error,
        actual_discarded_updates=4,trainable_parameters=sum(p.numel() for _,p in learned),
        updates=records,gradient_calibration=calibration,peak_gib=torch.cuda.max_memory_allocated()/2**30,
        two_step_cuda_joint_cfg_executed=True,weights_saved=False,formal_training_released=False,reasoning_semantic_benefit_proven=False,
        video_quality_verified=False,benchmark_targets_verified=False)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('status','trainable_parameters','peak_gib','formal_training_released')},ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
