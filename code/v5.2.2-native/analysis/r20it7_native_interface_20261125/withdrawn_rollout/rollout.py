"""Real-video supervised, two-denoising-step training prototype.

There is no generated-video teacher, reward, language reconstruction or
prefix/future task. The loss uses the same complete clean video/noise pair as
ordinary FM. This is not an identified physical-causality objective.
"""
import math
import random

import torch
from torch.func import functional_call
from torch.utils.checkpoint import checkpoint

from experiments.physical_content_r20i7.physical_content.objectives import FlowTask, full_video_objective


def condition_schedule(updates=400, accumulation=4, text_only_fraction=.05, seed=42):
    """Spread the existing 95/5 condition mixture across both joint phases."""
    if updates <= 0 or accumulation <= 0 or updates % 2:
        raise ValueError('Two equal phases and a positive effective batch are required')
    half = updates//2*accumulation
    count = half*text_only_fraction
    if not 0 <= text_only_fraction <= 1 or not float(count).is_integer():
        raise ValueError('The declared condition counts must be exactly representable')
    arms = ['joint']*(2*half)
    draws = random.Random(seed+72525)
    for begin in (0, half):
        for position in draws.sample(range(begin, begin+half), int(count)):
            arms[position] = 'text_only'
    return tuple(arms)


def shifted_sigmas(steps=50, shift=5., *, device='cpu'):
    if steps < 2 or not math.isfinite(shift) or shift <= 0:
        raise ValueError('Use the actual positive sampling shift and at least two steps')
    grid = torch.linspace(1, 0, steps+1, device=device)
    return shift*grid/(1+(shift-1)*grid)


def fixed_parameter_prediction(model, state, sigma, content, *, recompute=True):
    """Freeze reference parameters, but retain its derivative w.r.t. state.

    Plain no_grad() would incorrectly omit the unconditional state Jacobian
    from the next guided denoising step. Inner checkpointing is explicitly
    disabled; the outer closure re-enters functional_call with the same frozen
    parameters during backward recomputation.
    """
    constants = {n: p.detach() for n, p in model.named_parameters()}
    constants.update({n: b.detach() for n, b in model.named_buffers()})

    def predict(x):
        return functional_call(model, constants, (x, sigma, content),
                               {'checkpointing': False}, strict=True)

    return checkpoint(predict, state, use_reentrant=False) if recompute else predict(state)


def two_step_objective(model, clean, noise, positive, negative, valid, sigmas,
                       *, cfg=5., recompute=True, tail_weight=.2, fine_tail=True):
    if clean.shape != noise.shape or clean.ndim != 5 or clean.shape[0] != 1:
        raise ValueError('One complete video and matched noise are required')
    levels = torch.as_tensor(sigmas, device=clean.device, dtype=torch.float32)
    if levels.shape != (3,) or not bool(torch.isfinite(levels).all()):
        raise ValueError('Provide three finite coordinates for two denoising steps')
    if not bool((levels[:-1] > levels[1:]).all()) or not 0 <= float(levels[-1]) < float(levels[0]) <= 1:
        raise ValueError('Use decreasing denoising coordinates inside [0, 1]')
    if not math.isfinite(cfg) or cfg <= 0:
        raise ValueError('Use a finite positive guidance scale')
    start = (1-levels[0])*clean + levels[0]*noise
    state = start
    for index in range(2):
        conditional = model(state, levels[index], positive, checkpointing=recompute)
        unconditional = fixed_parameter_prediction(model, state, levels[index], negative, recompute=recompute)
        guided = unconditional + cfg*(conditional-unconditional)
        state = state + (levels[index+1]-levels[index])*guided
    # This equals (state - true_endpoint) / (sigma_end-sigma_start).
    # For two steps the second model input is its own first prediction, not a
    # new interpolation with the clean target. Reusing FM/tail supplies the
    # same valid-canvas and fine-region handling without a synonymous loss.
    effective_velocity = (state-start)/(levels[-1]-levels[0])
    target = noise-clean
    task = FlowTask(start, levels[0].expand(clean.shape[2]), target, 'two_denoising_steps')
    loss, parts = full_video_objective(effective_velocity, task, valid,
                                      tail_weight=tail_weight, fine_tail=fine_tail)
    endpoint = (1-levels[-1])*clean + levels[-1]*noise
    return loss, parts, {'generated_endpoint': state, 'target_endpoint': endpoint,
                         'effective_velocity': effective_velocity, 'sigmas': levels}
