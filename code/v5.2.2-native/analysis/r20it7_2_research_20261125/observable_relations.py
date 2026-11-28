"""Research prototype: native-latent relations, not flow/track/physics labels.

This module is NOT connected to a training or inference entrypoint.
Input shape is [batch, channels, time, height, width]. Invalid borders are
tensor-validity masks; no object locations or foreground masks are inferred.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch

Offset = tuple[int, int, int]


def default_offsets() -> tuple[Offset, ...]:
    spatial = [(0, dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
               if (dy, dx) != (0, 0)]
    displacements = {(0, 0)}
    for stride in (1, 2, 4, 8):
        displacements.update((stride * dy, stride * dx)
                             for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                             if (dy, dx) != (0, 0))
    temporal = [(dt, dy, dx) for dt in (1, 2, 4)
                for dy, dx in sorted(displacements)]
    return tuple(spatial + temporal)


def _slices(shape: tuple[int, int, int], offset: Offset,
            exclude_first_temporal: bool):
    left, right = [], []
    for axis, (n, delta) in enumerate(zip(shape, offset)):
        start, end = max(0, -delta), min(n, n - delta)
        if axis == 0 and offset[0] != 0 and exclude_first_temporal:
            start = max(start, 1, 1 - delta)
        if end <= start:
            return None
        left.append(slice(start, end))
        right.append(slice(start + delta, end + delta))
    return tuple(left), tuple(right)


def relations(z: torch.Tensor, offsets: Sequence[Offset] = default_offsets(),
              exclude_first_temporal: bool = True):
    """Return signed cross-state products and their valid tensor locations.

    Fixed channel normalization must be the native training normalization.
    There is no per-video recentering, spectrum matching or frame subtraction.
    """
    if z.ndim != 5:
        raise ValueError('expected B,C,T,H,W')
    b, c, t, h, w = z.shape
    out = z.new_zeros(b, len(offsets), t, h, w)
    valid = torch.zeros((1, len(offsets), t, h, w), dtype=torch.bool,
                        device=z.device)
    for k, offset in enumerate(offsets):
        pair = _slices((t, h, w), offset, exclude_first_temporal)
        if pair is None:
            continue
        left, right = pair
        a, d = z[(slice(None), slice(None), *left)], z[(slice(None), slice(None), *right)]
        out[(slice(None), k, *left)] = (a * d).sum(1) / math.sqrt(c)
        valid[(slice(None), k, *left)] = True
    return out, valid


def scaled_relation_error(clean: torch.Tensor, velocity_error: torch.Tensor,
                          sigma: torch.Tensor,
                          offsets: Sequence[Offset] = default_offsets(),
                          exclude_first_temporal: bool = True):
    """Exactly (Phi(clean + sigma*error) - Phi(clean))/sigma, stably.

    error = target_velocity - predicted_velocity. Expanded bilinear products
    avoid small-sigma division/cancellation. At sigma=0 this is the exact
    continuous extension. It is not a temporal finite-difference objective.
    """
    if clean.shape != velocity_error.shape or clean.ndim != 5:
        raise ValueError('clean and error must have the same B,C,T,H,W shape')
    if sigma.numel() not in (1, clean.shape[0]):
        raise ValueError('sigma must be scalar or one value per sample')
    b, c, t, h, w = clean.shape
    sigma = sigma.reshape(-1, 1, 1, 1, 1).to(clean)
    out = clean.new_zeros(b, len(offsets), t, h, w)
    valid = torch.zeros((1, len(offsets), t, h, w), dtype=torch.bool,
                        device=clean.device)
    for k, offset in enumerate(offsets):
        pair = _slices((t, h, w), offset, exclude_first_temporal)
        if pair is None:
            continue
        left, right = pair
        a, d = clean[(slice(None), slice(None), *left)], clean[(slice(None), slice(None), *right)]
        ea = velocity_error[(slice(None), slice(None), *left)]
        ed = velocity_error[(slice(None), slice(None), *right)]
        out[(slice(None), k, *left)] = (ea*d + a*ed + sigma*ea*ed).sum(1) / math.sqrt(c)
        valid[(slice(None), k, *left)] = True
    return out, valid


def valid_mse(error: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Each active relation channel has equal weight; invalid ones contribute 0."""
    expanded = valid.expand_as(error)
    counts = expanded.sum((0, 2, 3, 4))
    active = counts > 0
    if not active.any():
        return error.sum() * 0
    sums = (error.square() * expanded).sum((0, 2, 3, 4))
    return (sums[active] / counts[active]).mean()


def spatial_bands(z: torch.Tensor):
    """Signed orthonormal 2D Haar bands, independently per latent time.

    Prototype only: odd spatial sizes require a production border policy;
    rejecting them here avoids silently discarding real edge pixels.
    """
    if z.shape[-1] % 2 or z.shape[-2] % 2:
        raise ValueError('odd spatial size needs an explicit reversible border policy')
    a, b = z[..., 0::2, 0::2], z[..., 0::2, 1::2]
    c, d = z[..., 1::2, 0::2], z[..., 1::2, 1::2]
    return ((a+b+c+d)/2, (a-b+c-d)/2, (a+b-c-d)/2, (a-b-c+d)/2)

