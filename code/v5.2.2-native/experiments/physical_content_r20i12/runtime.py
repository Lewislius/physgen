"""The actual 1600-example, 400-update joint training computation."""
import copy
import math
import random

import torch

from experiments.physical_content_r20i9_2.physical_content.training_utils import lr_multiplier
from experiments.physical_content_r20i11.physical_content.training_conditions import condition_schedule
from .physical_content.caption_views import condition_inputs
from experiments.physical_content_r20i11.physical_content.process_correspondence import process_correspondence_loss
from experiments.physical_content_r20i9_2.physical_content.conditions import source_condition
from experiments.physical_content_r20i7.physical_content.objectives import flow_task, full_video_objective, reconstruct_clean


def role(name):
    if name.startswith('wan.') and name.endswith(('.lora_a', '.lora_b')):
        return 'native_video_lora'
    if name.startswith(('extractor.enhancement.', 'extractor.output_norm.')):
        return 'source_enhancement'
    if name.startswith('physical_sites.'):
        return ('physical_interface' if '.content.' in name or '.address.' in name
                else 'physical_execution')
    raise ValueError('Unspecified learned parameter: ' + name)


def sigma_for(train, update, micro):
    generator = torch.Generator().manual_seed(train['seed'] * 1000003 + update)
    order = torch.randperm(train['gradient_accumulation'], generator=generator)
    draws = torch.rand(train['gradient_accumulation'], generator=generator)
    fraction = (order[micro] + draws[micro]) / train['gradient_accumulation']
    return train['sigma_min'] + (train['sigma_max'] - train['sigma_min']) * fraction


def backward_objectives(generation, process, physical_parameters, *, process_weight, scale):
    """Process supervision trains the actual physical source/execution path.

    Native visual LoRA learns generation FM/tail. The same prediction supplies
    both objectives; no auxiliary predictor or second denoising forward is used.
    Gradients still pass through native operations to earlier physical sites.
    """
    if process is not None:
        torch.autograd.backward(process * (process_weight * scale),
            inputs=physical_parameters, retain_graph=True)
    (generation * scale).backward()


class TrainingSession:
    def __init__(self, model, train, loss, data, evidence, tokenizer, null_text, *, autocast=True):
        if (train['max_updates'], train['unique_samples'], train['gradient_accumulation'],
                train['phase_boundary'], train['save_every']) != (400, 1600, 4, 200, 100):
            raise ValueError('The actual training budget is1600/batch4/400, saving every100')
        if train['condition_probabilities'] != {'joint': .95, 'joint_null': .05}:
            raise ValueError('Use full and matched unconditional CFG arms')
        if loss != {'generation': dict(tail_weight=.2, tail_fraction=.25, fine_tail=True),
                    'process': dict(weight=.1, grid=[8,12], temperature=.2,
                                    gradient_scope='physical_source_and_execution')}:
            raise ValueError('Unknown training objective')
        if model.cfg['train'] != train or model.cfg['loss'] != loss:
            raise ValueError('Runtime and checkpoint recipe differ')
        self.model, self.train, self.loss = model, copy.deepcopy(train), copy.deepcopy(loss)
        self.data, self.evidence, self.tokenizer = data, evidence, tokenizer
        self.device = next(model.parameters()).device
        self.null_text = null_text.to(self.device)
        self.arms = condition_schedule(train)
        if len(data) != len(self.arms):
            raise ValueError('The unique data sequence must cover all400 actual updates')
        self.named = dict(model.named_parameters())
        if set(model.learned_names) != {n for n, p in self.named.items() if p.requires_grad}:
            raise ValueError('Learned parameter ownership differs')
        groups = {}
        for name in model.learned_names:
            p = self.named[name]
            if p.dtype != torch.float32:
                raise TypeError('All optimized parameters need FP32 storage')
            groups.setdefault((role(name), p.ndim >= 2), []).append(p)
        if set(train['peak_lrs']) != {r for r, _ in groups}:
            raise ValueError('Optimizer roles and configuration differ')
        if any(not math.isfinite(rate) or rate <= 0 for rate in train['peak_lrs'].values()):
            raise ValueError('Invalid learning rate')
        self.physical_parameters = tuple(self.named[name] for name in model.learned_names
            if role(name) != 'native_video_lora')
        self.optimizer = torch.optim.AdamW([
            dict(params=parameters, role=r, lr=train['peak_lrs'][r], eps=1e-8,
                 weight_decay=train['matrix_weight_decay'] if decay else 0.)
            for (r, decay), parameters in groups.items()], betas=(.9, .999), foreach=False)
        self.completed, self.cursor, self.autocast = 0, 0, bool(autocast)

    def step(self):
        train, update = self.train, self.completed + 1
        if update > train['max_updates']:
            raise ValueError('Training is already complete')
        self.model.train()
        for group in self.optimizer.param_groups:
            group['lr'] = train['peak_lrs'][group['role']] * lr_multiplier(train, update)
        self.optimizer.zero_grad(set_to_none=True)
        averages, examples = {}, []
        for micro in range(train['gradient_accumulation']):
            cursor = self.cursor + micro
            sample = self.data.get(cursor, device=self.device)
            null = self.arms[cursor] == 'joint_null'
            raw, text, request = condition_inputs(self.arms[cursor], sample, self.evidence, self.null_text)
            evidence = source_condition(raw)
            tokens = None if null else self.tokenizer(evidence)
            sigma = sigma_for(train, update, micro).to(self.device)
            noise = torch.randn(sample['latent'].shape, device=self.device,
                generator=torch.Generator(device=self.device).manual_seed(train['seed'] * 2000003 + cursor))
            task = flow_task(sample['latent'], noise, sigma)
            with torch.autocast(self.device.type, dtype=torch.bfloat16,
                                enabled=self.autocast, cache_enabled=False):
                content = self.model.prepare_content(evidence, text,
                    video_times=sample['times'], target_request=request,
                    source_tokens=tokens)
                prediction = self.model(task.noisy, sigma, content)
                generation, parts = full_video_objective(prediction, task, sample['valid'],
                                                   **self.loss['generation'])
                process = None if null else process_correspondence_loss(reconstruct_clean(task, prediction),
                    sample['latent'], sample['valid'], grid=self.loss['process']['grid'],
                    temperature=self.loss['process']['temperature'])
                parts['process'] = prediction.new_zeros(()) if process is None else process
                total = generation + self.loss['process']['weight'] * parts['process']
            if not bool(torch.isfinite(total)):
                raise FloatingPointError('Nonfinite actual generation loss')
            backward_objectives(generation, process, self.physical_parameters,
                process_weight=self.loss['process']['weight'],
                scale=1 / train['gradient_accumulation'])
            for key, value in dict(total=total, **parts).items():
                averages[key] = averages.get(key, 0.) + float(value.detach()) / train['gradient_accumulation']
            examples.append(dict(id=sample['id'], condition=self.arms[cursor], sigma=float(sigma),
                native_caption_variant='joint_null' if null else sample['caption_variant'],
                native_caption_words=len(request.split())))
            del content, prediction, total, generation, parts, sample, evidence, tokens, noise, task, process, raw, text
        grouped = {}
        for group in self.optimizer.param_groups:
            grouped.setdefault(group['role'], []).extend(group['params'])
        gradients = {r: float(torch.linalg.vector_norm(torch.stack([
            p.grad.float().norm() for p in parameters if p.grad is not None])))
            if any(p.grad is not None for p in parameters) else 0.
            for r, parameters in grouped.items()}
        norm = torch.nn.utils.clip_grad_norm_([self.named[n] for n in self.model.learned_names],
            train['optimizer_gradient_clip'], error_if_nonfinite=True)
        self.optimizer.step()
        self.completed, self.cursor = update, self.cursor + train['gradient_accumulation']
        return dict(update=update, cursor=self.cursor,
            phase='joint_adaptation' if update <= train['phase_boundary'] else 'joint_convergence',
            examples=examples, gradients=gradients, unclipped_gradient_norm=float(norm), **averages)

    def record(self, *, for_immediate_save=False):
        return dict(model=self.model.learned_checkpoint(for_immediate_save=for_immediate_save),
            train=copy.deepcopy(self.train), loss=copy.deepcopy(self.loss), optimizer=self.optimizer.state_dict(),
            update=self.completed, cursor=self.cursor, autocast=self.autocast,
            torch_rng=torch.get_rng_state(), python_rng=random.getstate(),
            cuda_rng=torch.cuda.get_rng_state_all() if self.device.type == 'cuda' else None)

    def restore(self, record):
        if (record['train'] != self.train or record['loss'] != self.loss
                or record['autocast'] != self.autocast
                or record['cursor'] != record['update'] * self.train['gradient_accumulation']
                or not 0 <= record['update'] <= self.train['max_updates']):
            raise ValueError('Resume state differs from the declared recipe')
        self.model.load_learned_checkpoint(record['model'])
        self.optimizer.load_state_dict(record['optimizer'])
        for state in self.optimizer.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor) and value.device.type == 'cpu':
                    state[key] = value.detach().clone()
        self.completed, self.cursor = record['update'], record['cursor']
        torch.set_rng_state(record['torch_rng'])
        random.setstate(record['python_rng'])
        if self.device.type == 'cuda':
            if record['cuda_rng'] is None:
                raise ValueError('CUDA resume needs the saved device RNG state')
            torch.cuda.set_rng_state_all(record['cuda_rng'])
