"""Space/time state matching on the actual generated clean-video prediction.

Targets are the cached real VAE latent. No RGB/temporal derivative, object
localizer, teacher, or independent predicted state is involved. Local spatial
samples are kept in the descriptor, not averaged into a pooled region value.
"""
import torch
from torch.nn import functional as F


def pack_regions(video, valid, cell):
    b, c, t, h, w = video.shape
    if valid.shape != (h, w):
        raise ValueError('Letterbox support and latent geometry disagree')
    padding = (0, (-w) % cell, 0, (-h) % cell)
    support = F.unfold(F.pad(valid.float()[None, None], padding), cell, stride=cell).mean(1)[0]
    values = video.float()*valid.float().sqrt()[None, None, None]
    values = values.permute(0, 2, 1, 3, 4).reshape(b*t, c, h, w)
    values = F.unfold(F.pad(values, padding), cell, stride=cell)
    values = values/support.clamp_min(1e-8).sqrt()[None, None]
    values = values.transpose(1, 2).reshape(b, t, -1, c*cell*cell)
    return values, support


def state_distribution_loss(estimate, target, weights=None, energy_floor=.02):
    target = target.detach().float()
    estimate = estimate.float()
    center = target.mean(-2, keepdim=True)
    keys, query = target-center, estimate-center
    scale = (keys.square().mean((-1, -2), keepdim=True)
             +energy_floor*target.square().mean((-1, -2), keepdim=True)).clamp_min(1e-6)
    squared_keys = keys.square().mean(-1).unsqueeze(-2)
    d = target.shape[-1]
    pred = (2*(query@keys.transpose(-1, -2))/d-squared_keys)/scale
    truth = (2*(keys@keys.transpose(-1, -2))/d-squared_keys)/scale
    if weights is not None:
        # Existing geometric support only, never a physical localization mask.
        bias = weights.clamp_min(1e-30).log()
        pred, truth = pred+bias, truth+bias
    p, q = pred.log_softmax(-1), truth.log_softmax(-1)
    error = (q.exp()*(q-p)).sum(-1)
    if weights is None:
        return error.mean(-1)
    return (error*weights).sum(-1)/weights.sum().clamp_min(1e-8)


def process_loss(predicted_clean, real, valid, cell=4, energy_floor=.02):
    if predicted_clean.shape != real.shape:
        raise ValueError('Predicted/real video must have identical geometry')
    predicted, support = pack_regions(predicted_clean, valid, cell)
    target, _ = pack_regions(real.detach(), valid, cell)
    spatial = state_distribution_loss(predicted, target, support, energy_floor).mean()
    # The first causal-VAE time slice has a different receptive field. Compare
    # temporal relations among subsequent slices; retain all slices spatially.
    if real.shape[2] > 2:
        p = predicted[:, 1:].transpose(1, 2)
        t = target[:, 1:].transpose(1, 2)
        error = state_distribution_loss(p, t, energy_floor=energy_floor)
        temporal = (error*support).sum()/support.sum().clamp_min(1e-8)/real.shape[0]
    else:
        temporal = predicted.sum()*0
    return (spatial+temporal)/2, dict(spatial=spatial, temporal=temporal)
