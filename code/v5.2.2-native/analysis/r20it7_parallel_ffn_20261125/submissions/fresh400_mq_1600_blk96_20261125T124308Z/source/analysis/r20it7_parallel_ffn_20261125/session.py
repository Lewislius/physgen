"""Joint training, resumable ordinary-noise draws and CFG-matched condition arms."""
import copy
import math
import random

import torch

from analysis.r20it7_parallel_ffn_20261125.factory import validate_config, model_record, restore_model
from analysis.r20it7_parallel_ffn_20261125.objectives import video_objective
from experiments.physical_content_r20i7.physical_content.objectives import flow_task


def condition_schedule(train):
    arms = []
    for stage, count in enumerate((train['phase_boundary'], train['max_updates']-train['phase_boundary'])):
        size = count*train['gradient_accumulation']
        null_count = size*train['condition_probabilities']['joint_null']
        if not float(null_count).is_integer():
            raise ValueError('The declared condition count must fit each 200-update phase')
        part = ['joint_null']*int(null_count)+['joint']*(size-int(null_count))
        random.Random(train['seed']+112530+stage).shuffle(part)
        arms.extend(part)
    return tuple(arms)


def role(name):
    if name.startswith('wan.') and name.endswith(('.lora_a','.lora_b')):
        return 'native_video_lora'
    if name.startswith('metaquery.queries.'):
        return 'queries'
    if name.startswith('enhancers.'):
        return 'enhancement'
    if name.startswith('physical_sites.'):
        return 'physical_ffn' if '.ffn.' in name else 'source_read'
    raise ValueError('Undeclared trainable parameter: '+name)


def lr_multiplier(train, update):
    if not 1 <= update <= train['max_updates']:
        raise ValueError('Optimizer update is outside the declared budget')
    if update <= train['warmup_updates']:
        return update/train['warmup_updates']
    if update <= train['phase_boundary']:
        return 1.
    fraction = (update-train['phase_boundary'])/(train['max_updates']-train['phase_boundary'])
    minimum = train['minimum_lr_ratio']
    return minimum+(1-minimum)*.5*(1+math.cos(math.pi*fraction))


class TrainingSession:
    def __init__(self, model, cfg, data, evidence, prefixes, null_text, *, autocast=True):
        validate_config(cfg)
        self.model, self.cfg = model, copy.deepcopy(cfg)
        self.data, self.evidence, self.prefixes = data, evidence, prefixes
        self.device = next(model.parameters()).device
        self.null_text = null_text.to(self.device)
        self.arms = condition_schedule(cfg['train'])
        if len(self.arms) != len(data):
            raise ValueError('Training schedule and original1600 sequence differ')
        self.named = dict(model.named_parameters())
        if set(model.learned_names) != {n for n,p in self.named.items() if p.requires_grad}:
            raise ValueError('No adapters or physical modules may be silently frozen')
        groups = {}
        for name in model.learned_names:
            parameter = self.named[name]
            if parameter.dtype != torch.float32:
                raise TypeError('Learned storage must be FP32')
            key = (role(name), parameter.ndim >= 2 and role(name) != 'queries')
            groups.setdefault(key, []).append(parameter)
        t = cfg['train']
        self.optimizer = torch.optim.AdamW([
            dict(params=parameters, role=r, lr=t['peak_lrs'][r],
                 weight_decay=t['matrix_weight_decay'] if decay else 0.,
                 eps=t['query_optimizer_eps'] if r == 'queries' else 1e-8)
            for (r,decay), parameters in groups.items()], betas=(.9,.999), foreach=False)
        self.completed, self.cursor, self.autocast = 0, 0, bool(autocast)

    def step(self):
        t, l = self.cfg['train'], self.cfg['loss']
        update = self.completed+1
        if update > t['max_updates']:
            raise ValueError('All declared updates are already complete')
        self.model.train()
        for group in self.optimizer.param_groups:
            group['lr'] = t['peak_lrs'][group['role']]*lr_multiplier(t, update)
        self.optimizer.zero_grad(set_to_none=True)
        averages, examples, active = {}, [], 0
        for micro in range(t['gradient_accumulation']):
            cursor = self.cursor+micro
            sample = self.data.get(cursor, device=self.device)
            null = self.arms[cursor] == 'joint_null'
            evidence = self.evidence.input(sample, drop=null)
            prefix = self.prefixes(evidence)
            # Match the measured IT7 sample's second draw, not only its
            # uniform distribution. Condition scheduling uses its own RNG.
            sigma_draw = torch.rand(2, generator=torch.Generator().manual_seed(t['seed']*1000003+cursor))[1]
            sigma = (t['sigma_min']+(t['sigma_max']-t['sigma_min'])*sigma_draw).to(self.device)
            noise = torch.randn(sample['latent'].shape, device=self.device,
                generator=torch.Generator(device=self.device).manual_seed(t['seed']*2000003+cursor))
            task = flow_task(sample['latent'], noise, sigma)
            with torch.autocast(self.device.type, dtype=torch.bfloat16,
                                enabled=self.autocast, cache_enabled=False):
                content = self.model.prepare_content(evidence, self.null_text if null else sample['text'],
                    video_times=sample['times'], prefix_ids=prefix)
                prediction = self.model(task.noisy, sigma, content)
                total, parts = video_objective(prediction, task, sample['latent'], sample['valid'],
                    update=update, process_weight=l['process']['weight'],
                    process_warmup=l['process']['warmup_updates'], physical_present=not null)
            (total/t['gradient_accumulation']).backward()
            for key, value in dict(total=total, **parts).items():
                averages[key] = averages.get(key,0.)+float(value.detach())/t['gradient_accumulation']
            active += not null
            examples.append(dict(id=sample['id'], condition=self.arms[cursor], sigma=float(sigma)))
            del content, prediction, parts, total, sample, evidence, prefix, noise, task
        grouped = {}
        for group in self.optimizer.param_groups:
            grouped.setdefault(group['role'], []).extend(group['params'])
        gradient_norms = {r:float(torch.linalg.vector_norm(torch.stack([
            p.grad.float().norm() for p in parameters if p.grad is not None])))
            if any(p.grad is not None for p in parameters) else 0.
            for r, parameters in grouped.items()}
        total_norm = torch.nn.utils.clip_grad_norm_([self.named[n] for n in self.model.learned_names],
            t['optimizer_gradient_clip'], error_if_nonfinite=True)
        self.optimizer.step()
        self.completed, self.cursor = update, self.cursor+t['gradient_accumulation']
        if active:
            # Report both batch mean and active mean: null zeros must not make
            # the process objective appear to improve, as with old source_cycle.
            averages['process_per_joint'] = averages['process']*t['gradient_accumulation']/active
        else:
            averages['process_per_joint'] = None
        return dict(update=update, cursor=self.cursor,
            phase='joint_adaptation' if update <= t['phase_boundary'] else 'joint_convergence',
            examples=examples, gradients=gradient_norms, unclipped_gradient_norm=float(total_norm), **averages)

    def record(self):
        return dict(model_record(self.model, self.cfg), optimizer=self.optimizer.state_dict(),
                    update=self.completed, cursor=self.cursor,
                    torch_rng=torch.get_rng_state(), python_rng=random.getstate(),
                    cuda_rng=torch.cuda.get_rng_state_all() if self.device.type == 'cuda' else None,
                    autocast=self.autocast)

    def restore(self, record):
        if (record['cursor'] != record['update']*self.cfg['train']['gradient_accumulation']
                or not 0 <= record['update'] <= self.cfg['train']['max_updates']
                or record['autocast'] != self.autocast):
            raise ValueError('Saved training progress/precision does not match this run')
        restore_model(self.model, self.cfg, record)
        self.optimizer.load_state_dict(record['optimizer'])
        self.completed, self.cursor = record['update'], record['cursor']
        torch.set_rng_state(record['torch_rng'])
        random.setstate(record['python_rng'])
        if self.device.type == 'cuda':
            if record['cuda_rng'] is None:
                raise ValueError('Saved CUDA RNG state is required')
            torch.cuda.set_rng_state_all(record['cuda_rng'])
