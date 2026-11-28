"""Actual candidate optimizer/condition/resume flow; no scheduler operations."""
import copy
import random

import torch

from training_protocol import condition_schedule, lr_multiplier, select_conditions
from process import video_objective
from experiments.physical_content_r20i7.physical_content.objectives import flow_task


def role(name):
    if name.startswith('wan.') and name.endswith(('.lora_a', '.lora_b')):
        return 'wan_video_lora'
    if name.startswith('source.'):
        return 'enhancement'
    if name.startswith('physical_blocks.'):
        return 'physics_write' if '.source_update.' in name else 'physics_read'
    raise ValueError('Undeclared trainable parameter: '+name)


class TrainingSession:
    def __init__(self, model, cfg, data, evidence, null_text, *, autocast=True):
        self.model, self.cfg, self.data, self.evidence = model, copy.deepcopy(cfg), data, evidence
        self.device = next(model.parameters()).device
        self.null_text = null_text.to(self.device)
        t = cfg['train']
        if t['condition_probabilities'] != {'joint': .95, 'joint_null': .05}:
            raise ValueError('The candidate trains full and genuinely unconditional predictions')
        if t['task_probabilities'] != {'uniform': 1.0}:
            raise ValueError('No prefix/future task or mixed-noise task is enabled')
        self.arms = condition_schedule(t['max_updates'], t['gradient_accumulation'],
                                       t['interface_updates'], t['seed'])
        if len(data) != len(self.arms) or model.interface_updates != t['interface_updates']:
            raise ValueError('Data, model stages and optimizer schedule must agree')
        parameters, grouped = dict(model.named_parameters()), {}
        for name in model.learned_names:
            parameter = parameters[name]
            if parameter.dtype != torch.float32:
                raise TypeError('Learned parameters require FP32 storage')
            key = (role(name), parameter.ndim>=2)
            grouped.setdefault(key, []).append(parameter)
        groups = [dict(params=values, role=r, lr=t['peak_lrs'][r],
                       weight_decay=t['matrix_weight_decay'] if decay else 0.)
                  for (r, decay), values in grouped.items()]
        self.optimizer = torch.optim.AdamW(groups, betas=(.9, .999), eps=1e-8, foreach=False)
        self.completed, self.cursor, self.autocast = 0, 0, autocast

    def step(self):
        t = self.cfg['train']
        update = self.completed+1
        if update>t['max_updates']:
            raise ValueError('All declared optimizer updates are already complete')
        self.model.train()
        phase = self.model.set_phase(update)
        for group in self.optimizer.param_groups:
            group['lr'] = t['peak_lrs'][group['role']]*lr_multiplier(update,
                native_lora=group['role']=='wan_video_lora', interface_updates=t['interface_updates'],
                maximum=t['max_updates'], physics_warmup=t['physics_warmup'],
                lora_warmup=t['video_lora_warmup'], peak_end=t['peak_end_update'],
                minimum=t['minimum_lr_ratio'])
        self.optimizer.zero_grad(set_to_none=True)
        averages, examples = {}, []
        active_count, active_process, active_raw_process = 0, 0., 0.
        accumulation = t['gradient_accumulation']
        for micro in range(accumulation):
            cursor = self.cursor+micro
            sample = self.data.get(cursor, device=self.device)
            arm = self.arms[cursor]
            evidence = self.evidence.input(sample, drop=arm=='joint_null')
            evidence, text = select_conditions(arm, evidence, sample['text'], evidence, self.null_text)
            draws = torch.rand(2, generator=torch.Generator().manual_seed(t['seed']*1000003+cursor))
            sigma = (t['sigma_min']+(t['sigma_max']-t['sigma_min'])*draws[1]).to(self.device)
            noise = torch.randn(sample['latent'].shape, device=self.device,
                generator=torch.Generator(device=self.device).manual_seed(t['seed']*2000003+cursor))
            task = flow_task(sample['latent'], noise, sigma)
            with torch.autocast(self.device.type, dtype=torch.bfloat16,
                                enabled=self.autocast, cache_enabled=False):
                content = self.model.prepare_content(evidence, text, video_times=sample['times'])
                prediction = self.model(task.noisy, task.frame_sigma, content)
                p = self.cfg['loss']['process']
                total, parts = video_objective(prediction, task, sample['latent'], sample['valid'],
                    update=update, process_weight=p['weight'], process_warmup=p['warmup'],
                    physical_present=content['memory'] is not None,
                    fine_tail=self.cfg['loss']['generation']['fine_tail'])
            (total/accumulation).backward()
            if content['memory'] is not None:
                active_count += 1
                active_process += float(parts['process'].detach())
                active_raw_process += float(parts['raw_process'].detach())
            for key, value in dict(total=total, **parts).items():
                averages[key] = averages.get(key, 0.)+float(value.detach())/accumulation
            examples.append(dict(id=sample['id'], condition=arm, sigma=float(sigma)))
            del sample, evidence, content, prediction, task, total, parts, noise
        grouped = {}
        for group in self.optimizer.param_groups:
            grouped.setdefault(group['role'], []).extend(group['params'])
        gradients = {r: float(torch.nn.utils.clip_grad_norm_(ps, t['grad_clip_per_group'],
                     error_if_nonfinite=True)) for r, ps in grouped.items()}
        self.optimizer.step()
        self.completed, self.cursor = update, self.cursor+accumulation
        return dict(update=update, cursor=self.cursor, phase=phase, examples=examples,
                    gradients=gradients, active_physical_examples=active_count,
                    process_active_mean=active_process/active_count if active_count else None,
                    raw_process_active_mean=active_raw_process/active_count if active_count else None,
                    **averages)

    def record(self):
        parameters = dict(self.model.named_parameters())
        return dict(schema=self.model.schema, config=copy.deepcopy(self.cfg),
            source_layers=list(self.model.sites), lora_targets=list(self.model.video_lora_targets),
            model={n: parameters[n].detach().cpu().clone() for n in self.model.learned_names},
            constants={k: getattr(self.model.source, k).detach().cpu().clone() for k in ('mean', 'scale')},
            optimizer=self.optimizer.state_dict(), update=self.completed, cursor=self.cursor,
            autocast=self.autocast, rng=torch.get_rng_state(), python_rng=random.getstate(),
            cuda_rng=torch.cuda.get_rng_state_all() if self.device.type=='cuda' else None)

    def restore(self, record):
        if record['config'] != self.cfg or record['autocast'] != self.autocast:
            raise ValueError('Resume configuration or precision differs')
        completed, cursor = record['update'], record['cursor']
        if not 0<=completed<=self.cfg['train']['max_updates'] or cursor!=completed*self.cfg['train']['gradient_accumulation']:
            raise ValueError('Checkpoint update and data cursor disagree')
        restore_model(self.model, record)
        self.optimizer.load_state_dict(record['optimizer'])
        self.completed, self.cursor = completed, cursor
        self.model.set_phase(max(1, completed))
        torch.set_rng_state(record['rng'])
        random.setstate(record['python_rng'])
        if self.device.type=='cuda':
            if record['cuda_rng'] is None:
                raise ValueError('Missing CUDA RNG state')
            torch.cuda.set_rng_state_all(record['cuda_rng'])


def restore_model(model, record):
    if record['schema'] != model.schema or record['source_layers'] != list(model.sites):
        raise ValueError('Checkpoint belongs to a different architecture')
    if record['lora_targets'] != list(model.video_lora_targets):
        raise ValueError('Checkpoint LoRA targets differ')
    parameters = dict(model.named_parameters())
    if set(record['model']) != set(model.learned_names) or set(record['constants']) != {'mean', 'scale'}:
        raise ValueError('Incomplete or extra learned state')
    for name, value in record['model'].items():
        if value.shape != parameters[name].shape:
            raise ValueError('Checkpoint shape mismatch: '+name)
    for name, value in record['constants'].items():
        if value.shape != getattr(model.source, name).shape:
            raise ValueError('Source normalization shape mismatch')
    with torch.no_grad():
        for name, value in record['model'].items():
            parameters[name].copy_(value)
        for name, value in record['constants'].items():
            getattr(model.source, name).copy_(value)
