"""Observed full-video state order and signed spatial structure supervision."""
import torch
from torch.nn import functional as F


def pooled_states(video, valid, cell):
    batch, channels, frames, height, width = video.shape
    if valid.shape != (height, width):
        raise ValueError("Training support and supervision geometry differ")
    video = video.permute(0, 2, 1, 3, 4).reshape(batch*frames, channels, height, width)
    support = F.avg_pool2d(valid[None, None].float(), cell, cell,
                           ceil_mode=True, count_include_pad=False)
    pooled = F.avg_pool2d(video.float()*valid[None, None], cell, cell,
                          ceil_mode=True, count_include_pad=False)/support.clamp_min(1e-8)
    ph, pw = pooled.shape[-2:]
    states = pooled.reshape(batch, frames, channels, ph, pw).permute(0, 3, 4, 1, 2)
    states = states.reshape(batch*ph*pw, frames, channels)
    weights = support.expand(batch, -1, -1, -1).reshape(-1)
    return states, weights


def state_match_log_probabilities(estimate, true, energy_floor=0.02):
    """Match observed states by relative squared distance.

    A large common appearance vector must not make every pair appear equal.
    Reference variance sets the distance scale; a reference-energy floor
    prevents amplifying near-static encoder noise. This compares states and
    contains no temporal derivative, velocity target or forced-motion label.
    """
    center = true.mean(1, keepdim=True)
    keys = true-center
    query = estimate-center
    channels = true.shape[-1]
    energy = true.square().mean((-1, -2), keepdim=True)
    variance = keys.square().mean((-1, -2), keepdim=True)
    scale = (variance+energy_floor*energy).clamp_min(1e-6)
    key_energy = keys.square().mean(-1)[:, None, :]
    # Query squared norm is constant across candidate times and cancels in
    # softmax. Centering only improves numerical precision of the same metric.
    logits = (2*(query@keys.transpose(-1, -2))/channels-key_energy)/scale
    target_logits = (2*(keys@keys.transpose(-1, -2))/channels-key_energy)/scale
    return logits.log_softmax(-1), target_logits.log_softmax(-1)


def ordered_state_loss(predicted, target, valid, cell, energy_floor=0.02):
    if predicted.shape != target.shape:
        raise ValueError("Ordered states must use the same representation and geometry")
    if target.shape[2] < 2:
        return predicted.sum()*0
    # The causal VAE's first slice has a distinct temporal receptive field.
    true, support = pooled_states(target.detach()[:, :, 1:], valid, cell)
    estimate, _ = pooled_states(predicted[:, :, 1:], valid, cell)
    generated, real = state_match_log_probabilities(estimate, true, energy_floor)
    error = (real.exp()*(real-generated)).sum(-1).mean(-1)
    return (error*support).sum()/support.sum().clamp_min(1e-8)


def spatial_bands(video):
    a, b = video[..., ::2, ::2], video[..., ::2, 1::2]
    c, d = video[..., 1::2, ::2], video[..., 1::2, 1::2]
    return torch.cat(((a+b-c-d)/2, (a-b+c-d)/2, (a-b-c+d)/2), dim=1)


def spatial_structure_loss(predicted, target, valid, floor=0.04):
    if predicted.shape != target.shape or valid.shape != target.shape[-2:]:
        raise ValueError("Spatial supervision requires aligned real and predicted latents")
    height, width = target.shape[-2:]
    if height % 2 or width % 2:
        raise ValueError("The Wan latent grid must contain complete 2x2 spatial cells")
    a, b = spatial_bands(predicted.float()), spatial_bands(target.detach().float())
    support = torch.stack((valid[::2, ::2], valid[::2, 1::2],
                           valid[1::2, ::2], valid[1::2, 1::2])).amin(0)
    error = (a-b).square().mean(1).flatten(0, 1)
    energy = (a.square()+b.square()).mean(1).flatten(0, 1)
    weight = support[None]
    support = F.avg_pool2d(weight, 2, 2, ceil_mode=True, count_include_pad=False)
    error = F.avg_pool2d(error*weight, 2, 2, ceil_mode=True, count_include_pad=False)
    energy = F.avg_pool2d(energy*weight, 2, 2, ceil_mode=True, count_include_pad=False)
    ratio = error/(energy+floor*support).clamp_min(1e-8)
    weight = support.expand_as(ratio)
    return (ratio*weight).sum()/weight.sum().clamp_min(1e-8)
