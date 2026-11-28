"""Whole-video observed-process objective; isolated research implementation.

Records contain complete latent patches at TWO ordered times, not frame
differences, learned teachers, tracks, or handcrafted relation channels. A
characteristic kernel compares their joint distributions together with spatial
and temporal coordinates. This is a process-observation objective, not a law of
physics or evidence that reasoning has been used.

The kernel discrepancy is divided analytically by sigma**2. Its finite sigma=0
limit is evaluated without subtracting nearly equal kernel values. This removes
the incidental clean-estimate chain-rule attenuation, not an inference gate.
"""
from __future__ import annotations

import torch


def imq_secant_mmd(target, error_direction, coordinates, sigma, *,
                   bandwidths=(.5, 2., 8.), coordinate_scale=(.25, .25, .25)):
    """MMD((x + sigma*u, c), (x, c))/sigma**2, including sigma=0.

    x and u have shape [records, full_patch_channels]. The product of a
    Gaussian coordinate kernel and an inverse-multiquadric state kernel is
    positive definite. Coordinates are observations, not learned parameters.
    Keeping the diagonal gives the nonnegative empirical (V-statistic) MMD.
    This routine does not clamp a negative result to conceal numerical errors.
    """
    if target.ndim != 2 or error_direction.shape != target.shape:
        raise ValueError('Matched full-dimensional observed and predicted records required')
    if coordinates.shape != (target.shape[0], 3) or not target.shape[0]:
        raise ValueError('Each process record requires time/row/column coordinates')
    if any(c <= 0 for c in bandwidths) or any(c <= 0 for c in coordinate_scale):
        raise ValueError('Positive kernel scales required')
    # Only the small sampled kernel matrices use FP64, not the Wan forward.
    # FP64 also makes the known nonnegative empirical objective auditable.
    x = target.detach().double()
    u = error_direction.double()
    s = torch.as_tensor(sigma, device=x.device, dtype=torch.float64).reshape(())
    if not bool(torch.isfinite(s)) or not 0 <= float(s) <= 1:
        raise ValueError('The FM noise coordinate is in [0, 1]')
    n, d = x.shape
    # Direct distances avoid cancellation at identical / nearly equal records.
    # The sampled records are deliberately small enough for this workspace.
    xx = (x[:, None] - x[None]).square().mean(-1)
    uu = u.square().mean(1)
    cross_u = u@u.T/d
    ux = (u*x).mean(1)
    u_xj = u@x.T/d
    # b/s and c/s are the two one-sided distance increments.
    b_over_s = 2*(ux[:, None]-u_xj) + s*uu[:, None]
    c_over_s = 2*(ux[None]-u_xj.T) + s*uu[None]
    b, c = s*b_over_s, s*c_over_s
    cross_over_s2 = -2*cross_u
    cross = s.square()*cross_over_s2
    pos = coordinates.detach().double()/x.new_tensor(coordinate_scale)
    anchor = torch.exp(-.5*(pos[:, None]-pos[None]).square().sum(-1))
    result = []
    for width in bandwidths:
        a = width + xx
        # These are width + genuine squared distances, strictly positive.
        ab, ac, abc = a+b, a+c, a+b+c+cross
        if not bool((ab > 0).all() and (ac > 0).all() and (abc > 0).all()):
            raise FloatingPointError('Invalid IMQ distance denominator')
        numerator = (b_over_s*c_over_s*(2*a+b+c)
                     + cross_over_s2*(b*c-a.square()))
        divided_difference = width*numerator/(a*ab*ac*abc)
        result.append((anchor*divided_difference).sum()/anchor.sum())
    return torch.stack(result).mean().to(error_direction.dtype)


def patch_records(video, valid, patch=2):
    """Full channels of nonoverlapping patches, including real border pixels.

    valid is the existing geometric canvas support, never an object mask.
    Every retained patch carries all C*patch*patch channels. Invalid padded
    coordinates cannot carry a hidden payload in the process loss.
    """
    if video.ndim != 5 or video.shape[0] != 1:
        raise ValueError('One complete video, BCTHW, per microbatch')
    _, c, t, h, w = video.shape
    if valid.shape != (h, w) or h % patch or w % patch:
        raise ValueError('Use the native patch-aligned canvas and geometric support')
    if not bool(torch.isfinite(valid).all() and (valid >= 0).all() and (valid <= 1+1e-5).all()):
        raise ValueError('Invalid geometric support')
    weighted = video*valid.detach().to(video).sqrt()[None, None, None]
    records = weighted.reshape(1, c, t, h//patch, patch, w//patch, patch)
    records = records.permute(0, 2, 3, 5, 1, 4, 6).reshape(t, h//patch*w//patch, -1)
    support = valid.reshape(h//patch, patch, w//patch, patch).sum((1, 3)).flatten() > 0
    yy, xx = torch.meshgrid(torch.linspace(0, 1, h//patch, device=video.device),
                           torch.linspace(0, 1, w//patch, device=video.device), indexing='ij')
    return records[:, support], torch.stack((yy.flatten(), xx.flatten()), -1)[support]


def whole_video_process(clean, prediction_error, valid, times, sigma, *,
                        lags=(1, 4, 8), patches_per_time=6, generator=None,
                        return_matched_mse=False):
    """Compare actual clean estimates with real ordered state pairs.

    prediction_error = v_hat - (noise - clean). Therefore the actual clean
    estimate is clean - sigma*prediction_error. Every valid starting time is
    represented, with spatial subsampling solely to bound kernel workspace.
    Both frames in each ordered pair receive gradients. Nothing is generated
    or conditioned in temporal chunks; there is no separate process head.
    """
    if clean.shape != prediction_error.shape:
        raise ValueError('The FM error must cover the complete real video')
    r, xy = patch_records(clean.detach(), valid)
    u, _ = patch_records(-prediction_error, valid)
    t, spatial, _ = r.shape
    if times.shape != (1, t) or not bool(torch.isfinite(times).all()):
        raise ValueError('Measured latent timestamps required')
    if t < 2 or spatial == 0 or patches_per_time < 1:
        raise ValueError('Need a nonempty complete video process')
    elapsed = (times[0]-times[0, 0]).detach()
    if not bool((elapsed[1:] > elapsed[:-1]).all()):
        raise ValueError('Video timestamps must increase')
    progress = elapsed/elapsed[-1]
    terms, matched_mse = [], []
    for lag in lags:
        if lag >= t:
            continue
        pieces_r, pieces_u, positions = [], [], []
        for start in range(t-lag):
            indices = torch.randperm(spatial, device=clean.device, generator=generator)[:patches_per_time]
            pieces_r.append(torch.cat((r[start, indices], r[start+lag, indices]), -1))
            pieces_u.append(torch.cat((u[start, indices], u[start+lag, indices]), -1))
            positions.append(torch.cat((progress[start].expand(len(indices), 1), xy[indices]), -1))
        joined_r, joined_u = torch.cat(pieces_r), torch.cat(pieces_u)
        terms.append(imq_secant_mmd(joined_r, joined_u, torch.cat(positions), sigma))
        matched_mse.append(joined_u.square().mean())
    if not terms:
        raise ValueError('At least one process interval must fit the video')
    result = torch.stack(terms).mean()
    if return_matched_mse:
        # Research comparison on EXACTLY the same sampled support. This is
        # never added as another training term.
        return result, torch.stack(matched_mse).mean()
    return result
