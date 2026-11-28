"""IT6.3 fixed400 entry. Candidate status prevents accidental formal training."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import bootstrap  # noqa: F401
from physical_content.data import TrainingData
from physical_content.model import PhysicalModel
from physical_content.objectives import backward_micro
from physical_content.teacher import Teacher
from runtime import gpu_guard


def conditioning_arm(draw, cfg):
    joint = cfg['train']['condition_dropout']
    reasoning = cfg['train']['text_only_probability']
    if not (0 <= joint < 1 and 0 <= reasoning and joint+reasoning < 1):
        raise ValueError('Invalid conditioning probabilities')
    if draw < joint:
        return 'joint_null'
    if draw < joint+reasoning:
        return 'text_only'
    return 'joint_present'


def lr_multiplier(cfg,role,update):
    t=cfg['train']
    local=update-t['interface_updates'] if role=='wan_video_lora' else update
    if local<=0:
        return 0.
    warmup=t['video_lora_warmup'] if role=='wan_video_lora' else t['physics_warmup']
    if local<=warmup:
        return local/warmup
    if update<=t['peak_end_update']:
        return 1.
    fraction=(update-t['peak_end_update'])/(t['max_updates']-t['peak_end_update'])
    return t['minimum_lr_ratio']+(1-t['minimum_lr_ratio'])*.5*(1+math.cos(math.pi*fraction))


def save(model,optimizer,run,update,cursor):
    state=dict(config=model.cfg,model=model.trainable_state(),constants=model.constants(),
        optimizer=optimizer.state_dict(),update=update,cursor=cursor,
        rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
        source_layers=list(model.injection_layers),lora_targets=model.video_lora_targets)
    temp=run/'checkpoint.tmp.pt'
    torch.save(state,temp)
    os.replace(temp,run/'latest.pt')
    if update==model.cfg['train']['max_updates']:
        target=run/f'step{update:04d}.pt'
        if target.exists():
            raise FileExistsError(target)
        os.link(run/'latest.pt',target)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--resume',type=Path)
    p.add_argument('--describe',action='store_true')
    args=p.parse_args()
    cfg=json.loads(args.config.read_text())
    if args.describe:
        print(json.dumps(dict(version=cfg['version'],status=cfg['status'],
            updates=cfg['train']['max_updates'],text_only=cfg['train']['text_only_probability'],
            pool='blk-96g',actual_gpu='RTX6000',training_submitted=False),ensure_ascii=False))
        return
    if cfg['status']!='ready_for_training':
        raise RuntimeError('IT6.3 design/data/full-size integration is not finalized')
    if cfg['task']!='t2v' or cfg['train']['max_updates']!=400:
        raise ValueError('This entry implements the declared T2V fresh400 experiment')
    gpu=gpu_guard()  # Reject H100 before any foundation is loaded.
    torch.set_num_threads(4)
    torch.manual_seed(cfg['train']['seed'])
    torch.cuda.manual_seed_all(cfg['train']['seed'])
    random.seed(cfg['train']['seed'])
    data=TrainingData(cfg)
    run=Path(cfg['paths']['run_dir'])
    if (run/'latest.pt').exists() and not args.resume:
        raise FileExistsError('Existing IT6.3 run requires explicit same-run resume')
    run.mkdir(parents=True,exist_ok=True)
    model=PhysicalModel(cfg).train()
    optimizer=torch.optim.AdamW(model.optim_groups(),betas=(.9,.999),eps=1e-8,foreach=False)
    teacher=Teacher(cfg)
    null=torch.load(Path(cfg['paths']['cache'])/'base/null_text.pt',map_location='cpu',weights_only=True).float()[None].cuda()
    completed,cursor=0,0
    if args.resume:
        record=torch.load(args.resume,map_location='cpu',weights_only=False,mmap=True)
        if record['config']!=cfg:
            raise ValueError('Resume configuration must match the original run')
        model.restore_weights(record)
        optimizer.load_state_dict(record['optimizer'])
        completed,cursor=int(record['update']),int(record['cursor'])
        torch.set_rng_state(record['rng'])
        torch.cuda.set_rng_state_all(record['cuda_rng'])
        del record
    if cursor!=completed*cfg['train']['gradient_accumulation']:
        raise ValueError('Resume data cursor disagrees with optimizer updates')
    if (run/'config.json').exists() and json.loads((run/'config.json').read_text())!=cfg:
        raise ValueError('Existing run configuration differs; it must not be overwritten')
    (run/'config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2))
    if completed==400:
        if not (run/'step0400.pt').exists():os.link(args.resume,run/'step0400.pt')
        (run/'status.json').write_text(json.dumps(dict(status='complete',update=400,cursor=cursor)))
        print(json.dumps(dict(status='already_complete',update=completed)));return

    def log(kind,**kw):
        row=dict(kind=kind,time=time.time(),**kw)
        line=json.dumps(row,ensure_ascii=False)
        with (run/'train.jsonl').open('a') as stream:stream.write(line+'\n')
        print(line,flush=True)

    learned=set(model.learned_names)
    log('start',gpu=gpu,parameters=sum(p.numel() for n,p in model.named_parameters() if n in learned))
    for update in range(completed+1,401):
        begin=time.monotonic()
        phase=model.set_phase(update)
        for group in optimizer.param_groups:
            group['lr']=cfg['train']['peak_lrs'][group['role']]*lr_multiplier(cfg,group['role'],update)
        optimizer.zero_grad(set_to_none=True)
        averages={}
        for micro in range(cfg['train']['gradient_accumulation']):
            sample=data.get(cursor)
            draws=torch.rand(2,generator=torch.Generator().manual_seed(cfg['train']['seed']*1000003+cursor))
            arm=conditioning_arm(float(draws[0]),cfg)
            drop=arm!='joint_present'
            sigma=(cfg['train']['sigma_min']+(cfg['train']['sigma_max']-cfg['train']['sigma_min'])*draws[1]).cuda()
            noise=torch.randn(sample['latent'].shape,device='cuda',generator=torch.Generator(device='cuda').manual_seed(cfg['train']['seed']*2000003+cursor))
            evidence=teacher.input(sample,drop=drop)
            with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                values=backward_micro(model,evidence,sample,
                    null if arm=='joint_null' else sample['text'],
                    sigma,noise,update,cfg['train']['gradient_accumulation'],
                    caption_present=arm!='joint_null',physical_present=arm=='joint_present')
            for key,value in values.items():averages[key]=averages.get(key,0.)+value/cfg['train']['gradient_accumulation']
            log('micro',update=update,micro=micro+1,sample=sample['id'],
                conditioning_arm=arm,condition_dropped=drop,sigma=float(sigma),**values)
            cursor+=1
            del sample,evidence,noise
        roles={}
        for group in optimizer.param_groups:roles.setdefault(group['role'],[]).extend(group['params'])
        norms={role:float(torch.nn.utils.clip_grad_norm_(params,cfg['train']['grad_clip_per_group'],
                    error_if_nonfinite=True)) for role,params in roles.items()}
        optimizer.step()
        log('train',update=update,cursor=cursor,phase=phase,seconds=time.monotonic()-begin,
            gradients=norms,peak_gib=torch.cuda.max_memory_allocated()/2**30,**averages)
        if update%cfg['train']['save_every']==0 or update==400:save(model,optimizer,run,update,cursor)
        # A completed update is not a recoverable final model until saving
        # succeeds. In particular, a disk failure must not report completion.
        (run/'status.json').write_text(json.dumps(dict(status='complete' if update==400 else 'training',
                                                     update=update,cursor=cursor)))


if __name__=='__main__':
    main()
