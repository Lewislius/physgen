"""Joint native/source training, with one 200+200 data pass and explicit resume."""
import copy
import math
import random

import torch

from .native_process_model import loss
from experiments.physical_content_r20i7.physical_content.objectives import flow_task


def role(name):
    if name.startswith('source_bridges.'):
        return 'source_bridge'
    if name.startswith('wan.') and name.endswith('clock_query.weight'):
        return 'clock'
    if name.startswith('wan.') and name.endswith(('.lora_a', '.lora_b')):
        return 'native_lora'
    raise ValueError('Undeclared trainable parameter: '+name)


def condition_schedule(cfg):
    train = cfg['train']
    if train['condition_probabilities'] != {'joint':.95, 'joint_null':.05}:
        raise ValueError('The two CFG arms must both be trained')
    total = train['max_updates']*train['gradient_accumulation']
    boundary = train['phase_boundary']*train['gradient_accumulation']
    arms = ['joint']*total
    rng = random.Random(train['seed']+72572)
    # Exact 95/5 within each phase; neither phase is an untrained-null phase.
    for left,right in ((0,boundary),(boundary,total)):
        count=(right-left)*.05
        if int(count) != count:
            raise ValueError('Each declared phase must support the exact mixture')
        for i in rng.sample(range(left,right),int(count)):
            arms[i]='joint_null'
    return tuple(arms)


def lr_scale(update, train):
    maximum, boundary = train['max_updates'], train['phase_boundary']
    warmup = train['warmup_updates']
    if not 1 <= update <= maximum or not 0 < warmup < boundary < maximum:
        raise ValueError('Invalid joint training schedule')
    if update <= warmup:
        return update/warmup
    if update <= boundary:
        return 1.
    fraction=(update-boundary)/(maximum-boundary)
    return train['minimum_lr_ratio']+(1-train['minimum_lr_ratio'])*.5*(1+math.cos(math.pi*fraction))


class TrainingSession:
    def __init__(self, model, cfg, data, evidence, null_text, *, autocast=True):
        self.model,self.cfg,self.data,self.evidence=model,copy.deepcopy(cfg),data,evidence
        self.device=next(model.parameters()).device
        self.null_text=null_text.to(self.device)
        self.autocast=autocast
        self.arms=condition_schedule(cfg)
        if len(data) != len(self.arms):
            raise ValueError('Dataset length must match the one-pass update budget')
        self.learned_names=tuple(n for n,p in model.named_parameters() if p.requires_grad)
        groups={}
        for n,p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.dtype != torch.float32:
                raise TypeError('Store learned parameters in FP32')
            groups.setdefault(role(n),[]).append(p)
        if set(groups) != set(cfg['train']['peak_lrs']):
            raise ValueError('Every trainable role must have exactly one configured rate')
        self.optimizer=torch.optim.AdamW([
            dict(params=ps,role=r,lr=cfg['train']['peak_lrs'][r]) for r,ps in groups.items()],
            betas=(.9,.999),eps=1e-8,weight_decay=cfg['train']['matrix_weight_decay'],foreach=False)
        self.completed,self.cursor=0,0

    def step(self):
        train=self.cfg['train']; update=self.completed+1
        scale=lr_scale(update,train)
        self.model.train()
        for group in self.optimizer.param_groups:
            group['lr']=train['peak_lrs'][group['role']]*scale
        self.optimizer.zero_grad(set_to_none=True)
        averaged,examples={},[]
        for micro in range(train['gradient_accumulation']):
            cursor=self.cursor+micro
            row=self.data.get(cursor,device=self.device)
            empty=self.arms[cursor]=='joint_null'
            source=self.evidence.input(row,drop=empty)
            if any(str(s).strip() for s in source['relations']) == empty:
                raise ValueError('The cached source does not match the sampled condition')
            text=self.null_text if empty else row['text']
            generator=torch.Generator(device=self.device).manual_seed(train['seed']*2000003+cursor)
            sigma_draw=torch.rand((),generator=torch.Generator().manual_seed(train['seed']*1000003+cursor))
            sigma=(train['sigma_min']+(train['sigma_max']-train['sigma_min'])*sigma_draw).to(self.device)
            noise=torch.randn(row['latent'].shape,device=self.device,generator=generator)
            task=flow_task(row['latent'],noise,sigma)
            process_generator=torch.Generator(device=self.device).manual_seed(train['seed']*3000001+cursor)
            with torch.autocast(self.device.type,dtype=torch.bfloat16,enabled=self.autocast,cache_enabled=False):
                content=self.model.prepare_content(source,text,video_times=row['times'])
                prediction=self.model(task.noisy,sigma,content)
                total,parts=loss(prediction,task,row['latent'],row['valid'],row['times'],
                    process_weight=self.cfg['loss']['process']['weight'],process_generator=process_generator)
            if not bool(torch.isfinite(total)):
                raise FloatingPointError('Nonfinite complete-video objective')
            (total/train['gradient_accumulation']).backward()
            for k,v in parts.items():
                averaged[k]=averaged.get(k,0.)+float(v.detach())/train['gradient_accumulation']
            examples.append(dict(id=row['id'],condition=self.arms[cursor],sigma=float(sigma)))
            del row,source,noise,task,content,prediction,total,parts
        gradient_norm=float(torch.nn.utils.clip_grad_norm_(
            [p for p in self.model.parameters() if p.requires_grad],train['grad_clip'],error_if_nonfinite=True))
        self.optimizer.step()
        self.completed=update;self.cursor+=train['gradient_accumulation']
        return dict(update=update,cursor=self.cursor,
            phase='joint_adaptation' if update<=train['phase_boundary'] else 'joint_refinement',
            lr_scale=scale,examples=examples,unclipped_gradient_norm=gradient_norm,**averaged)

    def record(self):
        named=dict(self.model.named_parameters())
        return dict(schema=self.model.schema,config=copy.deepcopy(self.cfg),update=self.completed,cursor=self.cursor,
            source_layers=list(self.model.sites),lora_targets=list(self.model.lora_targets),
            model={n:named[n].detach().cpu().clone() for n in self.learned_names},
            constants={n:getattr(self.model,n).detach().cpu().clone() for n in ('source_mean','source_scale')},
            optimizer=self.optimizer.state_dict(),autocast=self.autocast)

    def restore(self,record):
        if record['config'] != self.cfg or record['autocast'] != self.autocast:
            raise ValueError('Resume must use the same declared training computation')
        u,c=record['update'],record['cursor']
        if not 0<=u<=self.cfg['train']['max_updates'] or c!=u*self.cfg['train']['gradient_accumulation']:
            raise ValueError('Checkpoint update and data cursor disagree')
        restore_model(self.model,record)
        self.optimizer.load_state_dict(record['optimizer'])
        self.completed,self.cursor=u,c
        # All stochastic training inputs are indexed by the data cursor;
        # native Wan/LoRA have no stochastic dropout in this configuration.


def restore_model(model,record):
    if record['schema'] != model.schema or record['source_layers'] != list(model.sites) or record['lora_targets'] != list(model.lora_targets):
        raise ValueError('Checkpoint architecture differs')
    named=dict(model.named_parameters())
    expected={n for n,p in named.items() if p.requires_grad}
    if set(record['model'])!=expected or set(record['constants'])!={'source_mean','source_scale'}:
        raise ValueError('Incomplete or extra trained state')
    with torch.no_grad():
        for name,value in record['model'].items():
            if value.shape!=named[name].shape:
                raise ValueError('Checkpoint shape differs: '+name)
            named[name].copy_(value)
        for name,value in record['constants'].items():
            if value.shape!=getattr(model,name).shape:
                raise ValueError('Checkpoint normalization differs')
            getattr(model,name).copy_(value)
