"""Whole-video joint FM and output relation supervision; research, not released.

No real RGB, temporal frame subtraction, teacher, ranking or wrong-condition
objective is used. Canvas weights below describe padding, not object masks.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from observable_relations import default_offsets, relations, scaled_relation_error, _slices


class RelationCodec(nn.Module):
    def __init__(self, offsets=None, mean=None, scale=None):
        super().__init__()
        self.offsets = tuple(offsets if offsets is not None else default_offsets())
        k = len(self.offsets)
        self.register_buffer('mean', torch.zeros(k) if mean is None else torch.as_tensor(mean).float().clone())
        self.register_buffer('scale', torch.ones(k) if scale is None else torch.as_tensor(scale).float().clone())
        if self.mean.shape != (k,) or self.scale.shape != (k,):
            raise ValueError('One fixed training statistic per observed relation channel')
        if not bool(torch.isfinite(self.mean).all() and torch.isfinite(self.scale).all() and (self.scale > 0).all()):
            raise ValueError('Invalid fixed relation statistics')

    def weights(self, shape, support):
        b, _, t, h, w = shape
        if b != 1 or support.shape != (h, w):
            raise ValueError('Use one full video and its native canvas support')
        # Existing valid_grid computes fractional areas in FP32; fully covered
        # cells can be a few ulps above 1. Do not reject valid original caches
        # or reinterpret this numerical tolerance as an object/feature clamp.
        if not bool(torch.isfinite(support).all() and (support >= 0).all() and (support <= 1+1e-5).all()):
            raise ValueError('Canvas support must be fractional area in [0,1]')
        field = support.float().expand(t, -1, -1)
        weights = support.new_zeros((1, len(self.offsets), t, h, w), dtype=torch.float32)
        for k, offset in enumerate(self.offsets):
            pair = _slices((t, h, w), offset, False)
            if pair is None:
                continue
            a, d = pair
            weights[(0, k, *a)] = field[a]*field[d]
        return weights

    def encode(self, clean, support):
        with torch.autocast(clean.device.type, enabled=False):
            # Include valid pairs involving the first native VAE time position.
            raw, _ = relations(clean.float(), self.offsets, exclude_first_temporal=False)
            weights = self.weights(clean.shape, support)
            value = (raw-self.mean[None, :, None, None, None])/self.scale[None, :, None, None, None]
            return value.masked_fill(weights == 0, 0), weights

    def output_error(self, clean, velocity_error, sigma):
        with torch.autocast(clean.device.type, enabled=False):
            error, _ = scaled_relation_error(clean.float(), velocity_error.float(),
                torch.as_tensor(sigma, device=clean.device, dtype=torch.float32),
                self.offsets, exclude_first_temporal=False)
            return error/self.scale[None, :, None, None, None]


def relation_mse(error, weights):
    if error.shape != weights.shape:
        raise ValueError('A relation error must have its exact support')
    counts = weights.sum((0, 2, 3, 4))
    active = counts > 0
    if not bool(active.any()):
        return error.sum()*0
    sums = (error.float().square()*weights).sum((0, 2, 3, 4))
    return (sums[active]/counts[active]).mean()


def _haar_axis(x, axis):
    n = x.shape[axis]
    pairs = n//2
    left = x.index_select(axis, torch.arange(0, 2*pairs, 2, device=x.device))
    right = x.index_select(axis, torch.arange(1, 2*pairs, 2, device=x.device))
    low, high = (left+right)/(2**.5), (left-right)/(2**.5)
    if n % 2:
        low = torch.cat((low, x.narrow(axis, n-1, 1)), axis)
    return torch.cat((low, high), axis)


def _support_axis(x, axis):
    n = x.shape[axis]
    pairs = n//2
    left = x.index_select(axis, torch.arange(0, 2*pairs, 2, device=x.device))
    right = x.index_select(axis, torch.arange(1, 2*pairs, 2, device=x.device))
    complete = torch.minimum(left, right)
    low = torch.cat((complete, x.narrow(axis, n-1, 1)), axis) if n % 2 else complete
    return torch.cat((low, complete), axis)


def spatial_detail_mse(error, support):
    """Signed 2-D frequency error. Odd edges are identity coefficients, not crops."""
    with torch.autocast(error.device.type, enabled=False):
        transformed = _haar_axis(_haar_axis(error.float(), -1), -2)
        weights = _support_axis(_support_axis(support.float(), -1), -2)
        h, w = weights.shape
        high = ((torch.arange(h, device=weights.device)[:, None] >= (h+1)//2)
                | (torch.arange(w, device=weights.device)[None, :] >= (w+1)//2))
        weights = weights*high
        count = weights.sum()*error.shape[0]*error.shape[1]*error.shape[2]
        if not bool(count > 0):
            return error.sum()*0
        return (transformed.square()*weights).sum()/count


@dataclass
class JointTask:
    video_noisy: torch.Tensor
    relation_noisy: torch.Tensor
    video_target: torch.Tensor
    relation_target: torch.Tensor
    weights: torch.Tensor
    sigma: torch.Tensor


def joint_task(clean, video_noise, relation_noise, sigma, support, codec):
    if clean.shape != video_noise.shape:
        raise ValueError('Native video noise shape changed')
    sigma = torch.as_tensor(sigma, device=clean.device, dtype=torch.float32)
    if sigma.numel() != 1 or not bool((sigma >= 0).all() and (sigma <= 1).all()):
        raise ValueError('One common diffusion coordinate in [0,1]')
    real_relation, weights = codec.encode(clean, support)
    if relation_noise.shape != real_relation.shape:
        raise ValueError('Separate relation noise must match the relation grid')
    relation_noise = relation_noise.masked_fill(weights == 0, 0)
    return JointTask((1-sigma)*clean+sigma*video_noise,
        (1-sigma)*real_relation+sigma*relation_noise, video_noise-clean,
        relation_noise-real_relation, weights, sigma)


def objective(predicted_video, predicted_relation, task, clean, support, codec,
              *, relation_weight, process_weight, detail_weight=.2):
    if not 0 <= detail_weight < 1 or relation_weight <= 0 or process_weight <= 0:
        raise ValueError('Explicit positive task weights are required')
    if predicted_video.shape != clean.shape or predicted_relation.shape != task.relation_target.shape:
        raise ValueError('Prediction/target mismatch; do not broadcast a wrong output')
    error = predicted_video.float()-task.video_target.float()
    count = support.sum()*error.shape[0]*error.shape[1]*error.shape[2]
    if not bool(count > 0):
        raise ValueError('Empty native video canvas')
    fm = (error.square()*support).sum()/count
    detail = spatial_detail_mse(error, support)
    generation = (1-detail_weight)*fm+detail_weight*detail
    relation_fm = relation_mse(predicted_relation-task.relation_target, task.weights)
    process_raw = relation_mse(codec.output_error(clean, -error, task.sigma), task.weights)
    # At high noise, Phi(E[z|x]) need not equal E[Phi(z)|x]. Do not force a
    # single uncertain target layout with the nonlinear output objective.
    # Joint relation FM still trains at all sigma. This weights a training
    # objective, never the reasoning input or inference execution amplitude.
    process = (1-task.sigma).square()*process_raw
    total = generation+relation_weight*relation_fm+process_weight*process
    return total, dict(fm=fm, detail=detail, generation=generation,
        relation_fm=relation_fm, process_raw=process_raw, process=process,
        weighted_relation=relation_weight*relation_fm, weighted_process=process_weight*process)
