"""Two-phase ordinary full-video training, with resumable condition scheduling."""
import math
import random
import torch
from .objectives import flow_task, full_video_objective, backward_full_video


def schedules(train):
    total = train['max_updates']*train['gradient_accumulation']
    boundary = train['interface_updates']*train['gradient_accumulation']
    conditions = train['condition_probabilities']
    tasks = train['task_probabilities']
    if set(conditions) != {'joint','text_only'} or tasks != {'uniform':1.0}:
        raise ValueError('Use the declared condition arms and ordinary full-video denoising')
    if (not all(math.isfinite(p) and 0 <= p <= 1 for p in conditions.values())
            or not math.isclose(sum(conditions.values()),1.,abs_tol=1e-9)):
        raise ValueError('Condition probabilities must sum to one')
    text_only = total*conditions['text_only']
    if (not float(text_only).is_integer() or not 0 <= boundary < total or text_only > total-boundary):
        raise ValueError('The declared mixture cannot fit this training budget')
    arms, kinds = ['joint']*total, ['uniform']*total
    # Frozen native + absent physics has no learned path in stage one. Preserve
    # the overall condition ratio by placing text-only samples in joint training.
    for index in random.Random(train['seed']+6505).sample(range(boundary,total),int(text_only)):
        arms[index] = 'text_only'
    return tuple(arms),tuple(kinds)


def lr_multiplier(train, role, update):
    local = update-train['interface_updates'] if role == 'wan_video_lora' else update
    if local <= 0:
        return 0.
    warmup = train['video_lora_warmup'] if role == 'wan_video_lora' else train['physics_warmup']
    if local <= warmup:
        return local/warmup
    if update <= train['peak_end_update']:
        return 1.
    fraction = (update-train['peak_end_update'])/(train['max_updates']-train['peak_end_update'])
    return train['minimum_lr_ratio']+(1-train['minimum_lr_ratio'])*.5*(1+math.cos(math.pi*fraction))


class TrainingSession:
    def __init__(self, model, data, evidence, *, autocast=True):
        self.model,self.data,self.evidence = model,data,evidence
        self.cfg,self.device = model.cfg,next(model.parameters()).device
        self.arms,self.tasks = schedules(self.cfg['train'])
        if len(data) != len(self.arms):
            raise ValueError('Data length and complete training schedule disagree')
        self.optimizer = torch.optim.AdamW(model.optim_groups(),betas=(.9,.999),eps=1e-8,foreach=False)
        self.completed,self.cursor,self.autocast = 0,0,autocast

    def step(self, *, audit_source_gradient=False):
        train,loss = self.cfg['train'],self.cfg['loss']['generation']
        update = self.completed+1
        if update > train['max_updates']:
            raise ValueError('The declared training budget is already complete')
        self.model.train()
        phase = self.model.set_phase(update)
        for group in self.optimizer.param_groups:
            group['lr'] = train['peak_lrs'][group['role']]*lr_multiplier(train,group['role'],update)
        self.optimizer.zero_grad(set_to_none=True)
        accumulation,averages,examples = train['gradient_accumulation'],{},[]
        for micro in range(accumulation):
            cursor = self.cursor+micro
            sample = self.data.get(cursor,device=self.device)
            # Noise and sigma depend on the sample cursor, not constructor RNG
            # consumption or the number of times a checkpoint was restored.
            draws = torch.rand(2,generator=torch.Generator().manual_seed(train['seed']*1000003+cursor))
            sigma = (train['sigma_min']+(train['sigma_max']-train['sigma_min'])*draws[1]).to(self.device)
            noise = torch.randn(sample['latent'].shape,device=self.device,
                generator=torch.Generator(device=self.device).manual_seed(train['seed']*2000003+cursor))
            arm,kind = self.arms[cursor],self.tasks[cursor]
            evidence = self.evidence.input(sample,drop=arm == 'text_only')
            task = flow_task(sample['latent'],noise,sigma,kind)
            with torch.autocast(self.device.type,dtype=torch.bfloat16,enabled=self.autocast,cache_enabled=False):
                content = self.model.prepare_content(evidence,sample['text'],video_times=sample['times'])
                prediction,source_cycle = self.model(task.noisy,task.frame_sigma,content,
                    source_cycle=True,valid=sample['valid'])
                generation,parts = full_video_objective(prediction,task,sample['valid'],**loss)
                source_cfg = self.cfg['loss']['source_cycle']
                source_weight = source_cfg['weight']*min(1.,update/source_cfg['warmup'])
                weighted_source_cycle = source_weight*source_cycle
                total = generation+weighted_source_cycle
                parts.update(source_cycle=source_cycle,weighted_source_cycle=weighted_source_cycle)
            if (audit_source_gradient and 'audited_generation_value_gradient' not in averages
                    and content['memory'] is not None):
                parameters=[p.weight for p in self.model.enhancement.kv.value_updates]
                norms={}
                for key,objective in (('generation',generation),('source_cycle',weighted_source_cycle)):
                    gradients=torch.autograd.grad(objective,parameters,retain_graph=True)
                    per_site=torch.stack([gradient.float().norm() for gradient in gradients])
                    norms[key]=float(per_site.norm())
                    averages['audited_'+key+'_per_site_value_gradients']=per_site.tolist()
                    del gradients,per_site
                averages['audited_generation_value_gradient']=norms['generation']
                averages['audited_source_value_gradient']=norms['source_cycle']
                averages['audited_source_gradient_ratio']=norms['source_cycle']/(norms['generation']+1e-20)
            backward_full_video(total,accumulation)
            for key,value in dict(total=total,**parts).items():
                averages[key] = averages.get(key,0.)+float(value.detach())/accumulation
            examples.append(dict(id=sample['id'],condition=arm,task=kind,sigma=float(sigma)))
            del sample,evidence,task,content,prediction,total,parts,noise,generation,source_cycle,weighted_source_cycle
        roles = {}
        for group in self.optimizer.param_groups:
            roles.setdefault(group['role'],[]).extend(group['params'])
        gradients = {role:float(torch.nn.utils.clip_grad_norm_(parameters,train['grad_clip_per_group'],
                     error_if_nonfinite=True)) for role,parameters in roles.items()}
        self.optimizer.step()
        self.completed,self.cursor = update,self.cursor+accumulation
        return dict(update=update,cursor=self.cursor,phase=phase,gradients=gradients,examples=examples,**averages)

    def record(self):
        return dict(self.model.model_record(),optimizer=self.optimizer.state_dict(),
            update=self.completed,cursor=self.cursor,rng=torch.get_rng_state(),
            python_rng=random.getstate(),
            cuda_rng=torch.cuda.get_rng_state_all() if self.device.type == 'cuda' else None,
            autocast=self.autocast)

    def restore(self, record):
        train = self.cfg['train']
        completed,cursor = int(record['update']),int(record['cursor'])
        if not 0 <= completed <= train['max_updates'] or cursor != completed*train['gradient_accumulation']:
            raise ValueError('Checkpoint data cursor disagrees with completed optimizer updates')
        if record['autocast'] != self.autocast:
            raise ValueError('Resume must use the same autocast policy')
        self.model.restore_weights(record)
        self.optimizer.load_state_dict(record['optimizer'])
        self.completed,self.cursor = completed,cursor
        self.model.set_phase(max(1,completed))
        torch.set_rng_state(record['rng'])
        random.setstate(record['python_rng'])
        if self.device.type == 'cuda':
            if record['cuda_rng'] is None:
                raise ValueError('CUDA resume requires the saved CUDA RNG state')
            torch.cuda.set_rng_state_all(record['cuda_rng'])
