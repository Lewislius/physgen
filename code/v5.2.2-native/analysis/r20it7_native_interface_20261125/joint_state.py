"""Ordered observed-state pairs for the held process-design revision.

The earlier temporal objective has real neighbours at several times, but each
predicted query is still one state. Its loss is separable across predicted
times: it has no mixed derivative between two generated states. Here a query
contains BOTH ordered predicted states and is compared with observed ordered
pairs from the same video. No frame differences, future-input task, trajectory,
language teacher, or ranking margin is used.

This module is not used by the already submitted four-update snapshot. A
successful check establishes the objective's computation, not better videos or
use of reasoning. It is intentionally not a new generation module.
"""
import torch

from process import _state_kl


def _pair_component(estimate, target, valid, *, energy_floor=.02,
                    query_batch=128):
    if estimate.shape != target.shape or target.ndim != 5:
        raise ValueError('Use corresponding complete predicted and real videos')
    if valid.shape != target.shape[-2:] or not bool(torch.isfinite(valid).all()):
        raise ValueError('Use the existing geometric video support')
    tolerance = 8*torch.finfo(torch.float32).eps*max(target.shape[-2:])
    if not bool(((valid >= 0) & (valid <= 1+tolerance)).all()) or not bool(valid.sum() > 0):
        raise ValueError('Invalid geometric video support')
    if energy_floor <= 0 or query_batch < 1:
        raise ValueError('Positive target scale and query workspace required')
    # The causal VAE's initial slice has a different time receptive field.
    # It remains supervised by the unchanged FM/spatial objectives.
    if target.shape[2] < 3:
        return estimate.sum()*0.
    with torch.autocast(target.device.type, enabled=False):
        observed = torch.cat((target[:, :, 1:-1], target[:, :, 2:]), dim=1).detach().float()
        predicted = torch.cat((estimate[:, :, 1:-1], estimate[:, :, 2:]), dim=1).float()
        # 96 actual latent channels, up to 3*7*7 observed pairs per query.
        # Temporal order is channel order, never a nearest-time permutation.
        # The loss remains spatially aligned; real pairs supply all keys.
        return _state_kl(predicted, observed, valid, spatial_radius=3,
                         temporal_radius=1, energy_floor=energy_floor,
                         query_batch=query_batch)


def ordered_state_pair_loss(estimate, target, valid, *, energy_floor=.02,
                            query_batch=128):
    """One temporal family with state marginals AND an ordered joint term.

    A joint-only descriptor has a concrete blind spot: for a static real
    video, [+error,-error] is orthogonal to every [real,real] key. Retaining
    each-state supervision prevents those two errors cancelling. The joint
    term adds cross-time dependence; the marginal is not a frame difference,
    output regularizer, or penalty requiring a static scene to move.
    Equal component weights are a candidate scale, not a calibrated result.
    """
    joint = _pair_component(estimate, target, valid, energy_floor=energy_floor,
                            query_batch=query_batch)
    if target.shape[2] < 3:
        return joint
    with torch.autocast(target.device.type, enabled=False):
        marginal = _state_kl(estimate[:, :, 1:], target[:, :, 1:], valid,
            spatial_radius=2, temporal_radius=2, energy_floor=energy_floor,
            query_batch=query_batch)
    return (marginal+joint)/2
