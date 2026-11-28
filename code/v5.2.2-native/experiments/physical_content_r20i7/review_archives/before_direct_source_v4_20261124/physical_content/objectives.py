"""Full-video FM task candidates, with no auxiliary head or wrong-condition loss.

Nonuniform noise changes the training input distribution, not the definition
of physical correctness. The target uses each frame's local noise coordinate.
"""
from dataclasses import dataclass
import math
import torch
from torch.nn import functional as F
from .source_response import process_noise_levels


@dataclass
class FlowTask:
    noisy: torch.Tensor
    frame_sigma: torch.Tensor
    target: torch.Tensor
    kind: str
    context_frames: int | None = None


def flow_task(clean, noise, sigma, kind, *, context_frames=None):
    if clean.shape != noise.shape or clean.ndim != 5 or clean.shape[0] != 1:
        raise ValueError('One full video and matched noise per microbatch')
    sigma = torch.as_tensor(sigma, device=clean.device, dtype=torch.float32)
    if sigma.numel() != 1 or not bool(torch.isfinite(sigma)) or not 0 < float(sigma) < 1:
        raise ValueError('Training noise coordinate must lie in (0, 1)')
    if kind == 'uniform':
        levels = sigma.reshape(()).expand(clean.shape[2])
    elif kind == 'earlier_context':
        levels = process_noise_levels(sigma.reshape(()), clean.shape[2], context_frames)
    else:
        raise ValueError('Unknown full-video task')
    broadcast = levels[None, None, :, None, None]
    return FlowTask((1-broadcast)*clean + broadcast*noise, levels, noise-clean, kind, context_frames)


def reconstruct_clean(task, prediction):
    return task.noisy - task.frame_sigma[None, None, :, None, None]*prediction


def _tail(error, mask, windows, fraction):
    terms = []
    for window in windows:
        numerator = F.avg_pool3d((error*mask)[:, None], window, stride=window, ceil_mode=True)
        support = F.avg_pool3d(mask[:, None], window, stride=window, ceil_mode=True)
        eligible = support > 0
        values = numerator[eligible]/support[eligible]
        if not values.numel():
            raise ValueError('No valid video area in tail objective')
        terms.append(values.topk(max(1, math.ceil(values.numel()*fraction))).values.mean())
    return torch.stack(terms).mean()


def full_video_objective(prediction, task, valid, *, tail_weight=.2, tail_fraction=.25,
                         fine_tail=False):
    if prediction.shape != task.target.shape:
        raise ValueError('Prediction must cover the whole target video')
    if not 0 <= tail_weight <= 1 or not 0 < tail_fraction <= 1:
        raise ValueError('Invalid generation objective weights')
    error = (prediction.float()-task.target.float()).square().mean(1)
    if valid.shape != error.shape[-2:]:
        raise ValueError('Validity mask must describe the full latent canvas')
    mask = valid.float()[None, None].expand_as(error)
    if not bool(mask.sum() > 0):
        raise ValueError('No valid video area')
    fm = (error*mask).sum()/mask.sum()
    t, h, w = error.shape[-3:]
    coarse = [(1,h,w), (min(4,t),h,w),
              (min(4,t),max(1,h//5),max(1,w//4)), (t,max(1,h//5),max(1,w//4))]
    tail = _tail(error, mask, coarse, tail_fraction) if tail_weight else fm
    if fine_tail and tail_weight:
        # Fine support is evaluated within each frame, with half the tail
        # weight still assigned to the existing coarse scales.
        fine = torch.stack([_tail(error[:, i:i+1], mask[:, i:i+1],
            [(1,min(2,h),min(2,w)), (1,min(4,h),min(4,w))], tail_fraction)
            for i in range(t)]).mean()
        tail = .5*tail + .5*fine
    total = (1-tail_weight)*fm + tail_weight*tail
    return total, dict(fm=fm, tail=tail)


def backward_full_video(total, accumulation=1):
    if accumulation < 1:
        raise ValueError('Positive accumulation count required')
    # Both physical modules and any enabled native LoRA receive gradients.
    (total/accumulation).backward()
