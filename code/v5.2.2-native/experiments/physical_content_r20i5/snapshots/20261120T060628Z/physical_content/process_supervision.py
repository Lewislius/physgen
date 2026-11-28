"""Observed full-video state matching in the executed field and generated latent."""
import torch
from torch.nn import functional as F


def normalized_execution_target(features):
    """Fixed channel normalization matching the executed condition's space.

    Never use a trainable prediction-side affine to define its own target.
    Normalization precedes loss pooling, just as in actual token execution.
    """
    value = features.permute(0, 2, 3, 4, 1).float()
    return F.layer_norm(value, (features.shape[1],)).permute(0, 4, 1, 2, 3)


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
