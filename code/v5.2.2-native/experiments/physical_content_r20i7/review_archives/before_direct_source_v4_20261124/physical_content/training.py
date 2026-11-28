"""Two-phase candidate training and resumable full-video task scheduling.

No job submission. Mixed noise is an input task, not an additional loss or a
claim that bidirectional Wan has learned a causal transition model.
"""
import math
import random
import torch
from .objectives import flow_task, full_video_objective, backward_full_video


def schedules(train):
    total = train['max_updates']*train['gradient_accumulation']
    boundary = train['interface_updates']*train['gradient_accumulation']
    conditions = train['condition_probabilities']
    tasks = train['task_probabilities']
    if set(conditions) != {'joint','text_only'} or set(tasks) != {'uniform','earlier_context'}:
        raise ValueError('Use the declared two condition arms and two full-video tasks')
    for probabilities in (conditions,tasks):
        if (not all(math.isfinite(p) and 0 <= p <= 1 for p in probabilities.values())
                or not math.isclose(sum(probabilities.values()),1.,abs_tol=1e-9)):
            raise ValueError('Schedule probabilities must sum to one')
    text_only,earlier = total*conditions['text_only'],total*tasks['earlier_context']
    if (not float(text_only).is_integer() or not float(earlier).is_integer()
            or not 0 <= boundary < total or text_only > total-boundary):
        raise ValueError('The declared mixture cannot fit this training budget')
    arms, kinds = ['joint']*total, ['uniform']*total
    # Frozen native + absent physics has no learned path in stage one. Preserve
    # the overall condition ratio by placing text-only samples in joint training.
    for index in random.Random(train['seed']+6505).sample(range(boundary,total),int(text_only)):
        arms[index] = 'text_only'
    for index in random.Random(train['seed']+7107).sample(range(total),int(earlier)):
        kinds[index] = 'earlier_context'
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

    def step(self):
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
            context_frames = (1+int(float(draws[0])*(sample['latent'].shape[2]-1))
                              if kind == 'earlier_context' else None)
            task = flow_task(sample['latent'],noise,sigma,kind,context_frames=context_frames)
            with torch.autocast(self.device.type,dtype=torch.bfloat16,enabled=self.autocast,cache_enabled=False):
                content = self.model.prepare_content(evidence,sample['text'],video_times=sample['times'])
                prediction = self.model(task.noisy,task.frame_sigma,content)
                total,parts = full_video_objective(prediction,task,sample['valid'],**loss)
            backward_full_video(total,accumulation)
            for key,value in dict(total=total,**parts).items():
                averages[key] = averages.get(key,0.)+float(value.detach())/accumulation
            examples.append(dict(id=sample['id'],condition=arm,task=kind,sigma=float(sigma),
                                 context_frames=context_frames))
            del sample,evidence,task,content,prediction,total,parts,noise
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
