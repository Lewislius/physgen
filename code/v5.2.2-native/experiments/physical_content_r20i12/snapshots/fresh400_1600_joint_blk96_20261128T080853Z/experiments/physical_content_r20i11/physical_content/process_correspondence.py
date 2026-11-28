"""Candidate process supervision from the existing real video latent.

This uses the actual generated clean-video estimate, not a separate future
predictor, physical label, optical flow or frame-difference target. It has not
yet been selected for a formal IT11 training configuration.
"""
import torch
from torch.nn import functional as F


def _spatial_features(video, valid, grid):
    t, h, w = video.shape[-3:]
    target = (t, min(h, grid[0]), min(w, grid[1]))
    mask = valid.float()[None, None, None].expand(1, 1, t, h, w)
    support = F.adaptive_avg_pool3d(mask, target)
    features = F.adaptive_avg_pool3d(video.float() * mask, target)
    features = features / support.clamp_min(1e-12)
    keep = support[0, 0, 0].flatten() > 0
    if keep.sum() < 2:
        raise ValueError('Process correspondence requires multiple valid spatial cells')
    # The mask describes only real versus padded image area, not object regions.
    features = features[0].permute(1, 2, 3, 0).flatten(1, 2)[:, keep]
    area = support[0, 0, 0].flatten()[keep]
    return F.normalize(features, dim=-1, eps=1e-6), area


def process_correspondence_loss(predicted_clean, clean, valid, *, grid=(8, 12),
                                temperature=.2):
    if (predicted_clean.shape != clean.shape or clean.ndim != 5 or clean.shape[0] != 1
            or clean.shape[2] < 3 or valid.shape != clean.shape[-2:]):
        raise ValueError('Use the same complete generated/real clip and valid image area')
    if temperature <= 0 or any(int(x) != x or x < 1 for x in grid):
        raise ValueError('Invalid process correspondence configuration')
    with torch.autocast(clean.device.type, enabled=False):
        prediction, area = _spatial_features(predicted_clean, valid, grid)
        with torch.no_grad():
            target, _ = _spatial_features(clean.detach(), valid, grid)
        # The first causal-VAE slice represents a single frame; subsequent
        # slices represent equal temporal spans. FM still supervises ALL slices.
        prediction, target = prediction[1:], target[1:]
        count = target.shape[0]
        gaps = sorted({1, max(1, count // 4), max(1, count // 2)})
        losses = []
        key_prior = area.log()[None, None, :]
        for gap in gaps:
            for reverse in (False, True):
                query_times = slice(gap, None) if reverse else slice(None, -gap)
                key_times = slice(None, -gap) if reverse else slice(gap, None)
                keys = target[key_times].transpose(-1, -2)
                reference = ((target[query_times] @ keys) / temperature + key_prior).softmax(-1)
                predicted = ((prediction[query_times] @ keys) / temperature + key_prior).log_softmax(-1)
                row = F.kl_div(predicted, reference, reduction='none').sum(-1)
                losses.append((row * area[None]).sum() / (row.shape[0] * area.sum()))
        return torch.stack(losses).mean()
