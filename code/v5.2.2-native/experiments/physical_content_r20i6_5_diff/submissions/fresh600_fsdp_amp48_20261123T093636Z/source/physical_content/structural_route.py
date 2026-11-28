"""Weak appearance-relation targets, never physical/correspondence ground truth.

The target is built from the real training latent on the exact Wan patch grid.
It only contributes to a loss: no target-derived tensor participates in the
generated value, source memory, or attention logits. Temporal planes are scored
separately so the same-frame self key cannot satisfy every temporal comparison.
"""
from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class StructuralTarget:
    descriptors: torch.Tensor
    support: torch.Tensor
    geometry: tuple


def patch_target(clean, valid, patch_size):
    if clean.ndim != 5 or clean.shape[0] != 1 or tuple(patch_size[:1]) != (1,):
        raise ValueError('One whole video and a temporal patch of one required')
    _, channels, frames, height, width = clean.shape
    ph, pw = map(int, patch_size[1:])
    if valid.shape != (height, width) or height % ph or width % pw:
        raise ValueError('Target and model patch geometry disagree')
    if not bool(torch.isfinite(clean).all()) or not bool(((valid >= 0) & (valid <= 1)).all()):
        raise ValueError('Invalid clean target or geometric support')
    with torch.no_grad(), torch.autocast(clean.device.type, enabled=False):
        values = clean.detach().float()[0].permute(1, 0, 2, 3)
        values = values * valid.detach().float().sqrt()[None, None]
        values = F.unfold(values, (ph, pw), stride=(ph, pw)).transpose(1, 2)
        support = F.unfold(valid.float()[None, None], (ph, pw), stride=(ph, pw)).mean(1)[0]
        # Padding support is geometric metadata, not an inferred object mask.
        values = values / support.clamp_min(1e-8).sqrt()[None, :, None]
        values = F.layer_norm(values, (channels * ph * pw,))
        values = F.normalize(values, dim=-1)
        return StructuralTarget(values.reshape(-1, values.shape[-1]), support.repeat(frames),
                                (frames, height // ph, width // pw))


def conditional_route_loss(probability, target, indices, valid, offsets, start, temperature=.2):
    """KL to the HEAD-MEAN executed weights, conditional on each temporal plane.

    This avoids requiring every attention head to learn the same distribution.
    It remains a weak structural target: visual resemblance is not causality.
    """
    if target is None:
        return probability.sum() * 0, probability.new_zeros(())
    if temperature <= 0 or probability.ndim != 4 or probability.shape[0] != 1:
        raise ValueError('Positive temperature and [1,heads,queries,neighbors] required')
    count = probability.shape[2]
    with torch.autocast(probability.device.type, enabled=False):
        p = probability.float().mean(1)[0]
        query_support = target.support[start:start+count]
        keys_support = target.support[indices] * valid.float()
        with torch.no_grad():
            query = target.descriptors[start:start+count]
            keys = target.descriptors[indices]
            similarity = torch.einsum('md,mkd->mk', query, keys) / temperature
        total = p.sum() * 0
        weight_total = p.new_zeros(())
        for gap in torch.unique(offsets[:, 0]).tolist():
            selected = offsets[:, 0] == gap
            usable = keys_support[:, selected]
            # No temporal/frame subtraction: compare the local states directly.
            active = usable.sum(-1) > 0
            weight = query_support * active
            logits = similarity[:, selected] + usable.clamp_min(1e-30).log()
            truth = logits.softmax(-1).detach()
            predicted = p[:, selected] * usable
            predicted = predicted / predicted.sum(-1, keepdim=True).clamp_min(1e-30)
            error = (truth * (truth.clamp_min(1e-30).log()
                              - predicted.clamp_min(1e-30).log())).sum(-1)
            total = total + (error * weight).sum()
            weight_total = weight_total + weight.sum()
        # Aggregate these across query chunks before dividing. Averaging already
        # normalized chunk losses would change the objective at image/time edges.
        return total, weight_total.detach()
