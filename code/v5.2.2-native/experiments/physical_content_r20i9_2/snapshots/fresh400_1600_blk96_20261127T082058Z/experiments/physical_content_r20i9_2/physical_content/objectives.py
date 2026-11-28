"""Observed-state process supervision on the actual final video prediction.

FM/tail supervise absolute appearance and content. This extra family compares
the generated state with same-index real spatial states and ordered real state
pairs. It is not a law of physics, a language teacher, or a clean-MSE duplicate.
The sigma normalization is evaluated algebraically before small differences
are rounded away. It never scales physical outputs or changes sampling.
"""
import math

import torch

from experiments.physical_content_r20i7.physical_content.objectives import full_video_objective


def normalized_kl(logq, direction, sigma):
    """KL(q || softmax(log q + sigma*u))/sigma^2, including sigma=0 limit.

    At small sigma, subtracting two log-softmax results then dividing can lose
    the entire signal. The small branch evaluates the SAME KL via exprel2 and
    log1p. The branch threshold selects a numerical formula, not a loss weight
    or a model gate. The large branch uses logsumexp to avoid exponent overflow.
    """
    logq, direction = logq.detach().double(), direction.double()
    sigma = torch.as_tensor(sigma, device=direction.device, dtype=torch.float64).reshape(())
    if not bool(torch.isfinite(sigma)) or not 0 <= float(sigma) <= 1:
        raise ValueError('An ordinary shared FM noise coordinate is required')
    q = logq.exp()
    centered = direction - (q*direction).sum(-1, keepdim=True)
    argument = sigma*centered
    small = argument.detach().abs().amax(-1) <= .05
    result = direction.new_zeros(direction.shape[:-1])
    if bool(small.any()):
        x, c, mass = argument[small], centered[small], q[small]
        # (exp(x)-1-x)/x**2, positive and smooth at zero. On |x|<=.05
        # the omitted term is below 1.1e-14 and no division by x is needed.
        exprel2 = .5+x*(1/6+x*(1/24+x*(1/120+x*(1/720+x*(1/5040+x/40320)))))
        t = (mass*c.square()*exprel2).sum(-1)
        z = sigma.square()*t
        # log1p(z)/z; safe at z=0 without a fake nonzero prediction error.
        close = z.detach().abs() < 1e-4
        ratio = torch.empty_like(z)
        ratio[close] = 1+z[close]*(-.5+z[close]*(1/3+z[close]*(-.25+z[close]/5)))
        ratio[~close] = torch.log1p(z[~close])/z[~close]
        result[small] = t*ratio
    if bool((~small).any()):
        if float(sigma) == 0:
            raise AssertionError('The zero-noise analytic limit is always in the small branch')
        result[~small] = torch.logsumexp(logq[~small]+argument[~small], -1)/sigma.square()
    return result


def local_state_relations(error, real, valid, sigma, *, spatial_radius,
                          temporal_radius, energy_floor=.02, query_batch=256):
    """error is FM prediction minus FM target, not a temporal frame difference."""
    b, channels, frames, height, width = real.shape
    if b != 1 or error.shape != real.shape or valid.shape != (height, width):
        raise ValueError('Use one complete corresponding predicted/real video')
    target = real.detach().float().permute(0, 2, 3, 4, 1).reshape(1, -1, channels)
    residual = error.float().permute(0, 2, 3, 4, 1).reshape_as(target)
    support = valid.detach().float().flatten()
    offsets = torch.cartesian_prod(
        torch.arange(-temporal_radius, temporal_radius+1, device=real.device),
        torch.arange(-spatial_radius, spatial_radius+1, device=real.device),
        torch.arange(-spatial_radius, spatial_radius+1, device=real.device))
    total = error.new_zeros((), dtype=torch.float64)
    count = frames*height*width
    for start in range(0, count, query_batch):
        indices = torch.arange(start, min(start+query_batch, count), device=real.device)
        active = support[indices % (height*width)] > 0
        indices = indices[active]
        if indices.numel() == 0:
            continue
        t, y, x = indices//(height*width), indices//width % height, indices % width
        ti, yi, xi = (position[:, None]+offsets[None, :, j]
                      for j, position in enumerate((t, y, x)))
        inside = (ti >= 0)&(ti < frames)&(yi >= 0)&(yi < height)&(xi >= 0)&(xi < width)
        address = yi.clamp(0, height-1)*width+xi.clamp(0, width-1)
        neighbour = ti.clamp(0, frames-1)*height*width+address
        mass = support[address]*inside
        fractions = mass/mass.sum(-1, keepdim=True)
        keys = target[:, neighbour]
        center = (keys*fractions[None, :, :, None]).sum(2, keepdim=True)
        basis = keys-center
        variation = basis.square().mean(-1)
        scale = ((variation+energy_floor*keys.square().mean(-1))*fractions[None]).sum(-1).clamp_min(1e-6)
        true_query = target[:, indices]-center.squeeze(2)
        logits = (2*torch.einsum('bqc,bqkc->bqk', true_query, basis)/channels-variation)/scale[..., None]
        logq = (logits.double()+mass.double().log()[None]).log_softmax(-1)
        # x0_hat = real - sigma*(v_pred-v_target). Derive the logit
        # perturbation from the residual directly; no real + tiny - real.
        direction = (-2*torch.einsum('bqc,bqkc->bqk', residual[:, indices], basis)
                     /channels/scale[..., None])
        loss = normalized_kl(logq, direction, sigma)
        total = total+(loss*support[indices % (height*width)][None]).sum()
    return total/(frames*support.sum())


def video_objective(prediction, task, real, valid, *, update, process_weight=.1,
                    process_warmup=32, physical_present=True,
                    temporal_scope='short_medium_long_observed_states'):
    if not math.isfinite(process_weight) or process_weight < 0 or update < 1 or process_warmup < 1:
        raise ValueError('Invalid process objective settings')
    if prediction.shape != real.shape or prediction.shape != task.target.shape:
        raise ValueError('Generated prediction must cover the complete target video')
    if not bool(torch.isfinite(valid).all() and (valid >= 0).all()) or not bool(valid.sum() > 0):
        raise ValueError('Use existing nonempty geometric support, not a learned localization mask')
    if not bool((task.frame_sigma == task.frame_sigma[0]).all()):
        raise ValueError('No mixed-noise or prefix/future task is enabled')
    if temporal_scope!='short_medium_long_observed_states':
        raise ValueError('Use the declared observed-state process supervision')
    generation, parts = full_video_objective(prediction, task, valid, fine_tail=True)
    spatial, temporal = generation.new_zeros(()), generation.new_zeros(())
    if physical_present and process_weight:
        with torch.autocast(prediction.device.type, enabled=False):
            error = prediction.float()-task.target.float()
            sigma = task.frame_sigma[0]
            spatial = local_state_relations(error, real, valid, sigma,
                spatial_radius=3, temporal_radius=0)
            if real.shape[2] >= 3:
                # Ordered pairs concatenate the two OBSERVED states. This
                # introduces cross-time dependence, not a frame-difference
                # target or a ranking/endpoint loss. Frame zero has a distinct
                # causal-VAE receptive field and remains in spatial/FM loss.
                pair_terms=[]
                for gap in sorted({1,real.shape[2]//4,real.shape[2]//2}):
                    if gap<1 or real.shape[2]-1<=gap:continue
                    observed_pair=torch.cat((real[:,:,1:-gap],real[:,:,1+gap:]),1)
                    error_pair=torch.cat((error[:,:,1:-gap],error[:,:,1+gap:]),1)
                    pair_terms.append(local_state_relations(error_pair,observed_pair,valid,sigma,
                        spatial_radius=3,temporal_radius=1))
                joint=torch.stack(pair_terms).mean()
                marginal = local_state_relations(error[:, :, 1:], real[:, :, 1:], valid, sigma,
                    spatial_radius=2, temporal_radius=2)
                temporal = .5*(joint+marginal)
                process = .5*(spatial+temporal)
            else:
                process = spatial
    else:
        process = spatial
    weighted = process_weight*min(1., update/process_warmup)*process
    total = generation+weighted
    if not bool(torch.isfinite(total)):
        raise FloatingPointError('Nonfinite video objective')
    return total, dict(parts, generation=generation, process=process,
        spatial_state=spatial, temporal_state=temporal, weighted_process=weighted)
