"""Observed states of the actual predicted video: content and time matching.

The target is the existing real-video VAE latent, not an internal predicted P.
No frame differences, RGB decoder, object labels or teacher are used here.
"""
import torch
from torch.nn import functional as F


def packed_states(video, valid, cell):
    """Keep every channel and spatial sample within a cell, rather than average.

    This is only a reshape for the loss, not a generated condition or compressed
    representation. `valid` is the existing letterbox support, not localization.
    """
    batch, channels, frames, height, width = video.shape
    if valid.shape != (height, width):
        raise ValueError("Training support and supervision geometry differ")
    if not isinstance(cell, int) or cell < 1:
        raise ValueError("State cell must be a positive integer")
    video = video.permute(0, 2, 1, 3, 4).reshape(batch*frames, channels, height, width)
    padding = (0, (-width) % cell, 0, (-height) % cell)
    mask = valid.float()[None, None]
    values = F.unfold(F.pad(video.float()*mask.sqrt(), padding), cell, stride=cell)
    support = F.unfold(F.pad(mask, padding), cell, stride=cell).mean(1)[0]
    regions = values.shape[-1]
    # Normalize using valid target geometry only. Partial boundary cells should
    # have the same units as full cells, while zero support remains exactly zero.
    values = values/support.clamp_min(1e-8).sqrt()[None, None]
    states = values.reshape(batch, frames, channels*cell*cell, regions)
    states = states.permute(0, 3, 1, 2).reshape(batch*regions, frames, -1)
    weights = support.expand(batch, -1).reshape(-1)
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


def observed_state_loss(predicted, target, valid, cell, energy_floor=0.02):
    if predicted.shape != target.shape:
        raise ValueError("Ordered states must use the same representation and geometry")
    if target.shape[2] < 2:
        zero = predicted.sum()*0
        return zero, dict(order=zero, content=zero)
    # The causal VAE's first slice has a distinct temporal receptive field.
    true, support = packed_states(target.detach()[:, :, 1:], valid, cell)
    estimate, _ = packed_states(predicted[:, :, 1:], valid, cell)
    generated, real = state_match_log_probabilities(estimate, true, energy_floor)
    error = (real.exp()*(real-generated)).sum(-1).mean(-1)
    denominator = support.sum().clamp_min(1e-8)
    order = (error*support).sum()/denominator
    # A time softmax alone cannot see query components orthogonal to every
    # reference state change (and sees no errors for an entirely static target).
    # Anchor the actual state content too. Both scale terms depend on the real
    # target, never prediction norm; making a prediction larger cannot shrink
    # this penalty. This is normalized reconstruction, not a physics oracle.
    energy = true.square().mean((-1, -2))
    video_energy = (energy*support).sum()/denominator
    content_error = (estimate-true).square().mean((-1, -2))
    content_error = content_error/(energy+energy_floor*video_energy).clamp_min(1e-6)
    content = (content_error*support).sum()/denominator
    return order+content, dict(order=order, content=content)


def ordered_state_loss(predicted, target, valid, cell, energy_floor=0.02):
    """Compatibility entry: use the complete process objective, not KL alone."""
    return observed_state_loss(predicted, target, valid, cell, energy_floor)[0]
