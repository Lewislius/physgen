"""Observed latent-state supervision on the final full-video prediction.

This is not a physical law, source-reconstruction task, or extra clean MSE.
Each query stays anchored to the real video at the same time and location.
Unlike the former 192/768-dimensional patch descriptors against 9/45 keys,
native 48-channel states use 49 spatial or up to 125 spatiotemporal keys.
That removes the fixed 8/44 rank ceiling, but does not guarantee full rank in
uniform/repetitive videos. FM still supervises absolute content and colour.

Query batching below only reduces loss workspace; the generator still sees
and predicts the entire video together. No neighbourhood values are written
into the generator, and no object/foreground localization is used.
"""
import math

import torch

from experiments.physical_content_r20i7.physical_content.objectives import full_video_objective


def _state_kl(estimate, target, valid, *, spatial_radius, temporal_radius,
              energy_floor=.02, query_batch=512):
    b, channels, frames, height, width = target.shape
    real = target.detach().float().permute(0, 2, 3, 4, 1).reshape(b, -1, channels)
    predicted = estimate.float().permute(0, 2, 3, 4, 1).reshape_as(real)
    spatial_support = valid.detach().float().flatten()
    device = target.device
    offsets = torch.cartesian_prod(
        torch.arange(-temporal_radius, temporal_radius+1, device=device),
        torch.arange(-spatial_radius, spatial_radius+1, device=device),
        torch.arange(-spatial_radius, spatial_radius+1, device=device))
    error_sum = estimate.new_zeros((), dtype=torch.float64)
    for start in range(0, frames*height*width, query_batch):
        query_index = torch.arange(start, min(start+query_batch, frames*height*width), device=device)
        t = query_index//(height*width)
        y, x = query_index//width % height, query_index % width
        ti, yi, xi = (coordinate[:, None]+offsets[None, :, j]
                      for j, coordinate in enumerate((t, y, x)))
        in_bounds = (ti>=0)&(ti<frames)&(yi>=0)&(yi<height)&(xi>=0)&(xi<width)
        # Clipped indices are only safe gather addresses. Out-of-range
        # candidates receive exactly zero probability; no model output cap.
        spatial_index = yi.clamp(0, height-1)*width+xi.clamp(0, width-1)
        index = ti.clamp(0, frames-1)*height*width+spatial_index
        keys = real[:, index]
        mass = spatial_support[spatial_index]*in_bounds
        query_mass = spatial_support[query_index % (height*width)]
        active = query_mass>0
        if not bool(active.any()):
            continue
        keys, mass, query_mass = keys[:, active], mass[active], query_mass[active]
        query_index = query_index[active]
        proportions = mass/mass.sum(-1, keepdim=True)
        center = (keys*proportions[None, :, :, None]).sum(2, keepdim=True)
        centered = keys-center
        variance = centered.square().mean(-1)
        scale = ((variance+energy_floor*keys.square().mean(-1))*proportions[None]).sum(-1)
        scale = scale.clamp_min(1e-6)
        same_state = real[:, query_index]-center.squeeze(2)
        truth = (2*torch.einsum('bqc,bqkc->bqk', same_state, centered)/channels-variance)/scale[..., None]
        difference = (2*torch.einsum('bqc,bqkc->bqk',
            predicted[:, query_index]-real[:, query_index], centered)/channels)/scale[..., None]
        # KL is second order in small state errors. At low sigma its signal
        # can fall below FP32 cancellation accuracy. Only these small local
        # distributions use FP64, not the model or the 48-channel descriptor.
        support_bias = mass.double().log()[None]  # log(0) excludes padding.
        log_target = (truth.double()+support_bias).log_softmax(-1)
        log_prediction = (truth.double()+difference.double()+support_bias).log_softmax(-1)
        # Excluded keys have log p=log q=-inf. Zero their log difference before
        # multiplication; 0*(-inf-(-inf)) would otherwise produce NaNs.
        difference_logp = (log_target-log_prediction).masked_fill(mass[None]==0, 0.)
        loss = (log_target.exp()*difference_logp).sum(-1)
        error_sum = error_sum+(loss*query_mass[None]).sum()
    return error_sum/(b*frames*spatial_support.sum())


def process_loss(predicted_clean, real, valid, *, energy_floor=.02, query_batch=512):
    if predicted_clean.shape != real.shape or real.ndim != 5:
        raise ValueError('Process compares full predicted and true latent videos')
    if valid.shape != real.shape[-2:] or not bool(torch.isfinite(valid).all()):
        raise ValueError('Use the existing geometric letterbox support')
    # The existing valid_grid computes pixel-cell overlaps in FP32; a fully
    # covered cell can be 1.0000015. Keep those geometric weights unchanged.
    tolerance = 8*torch.finfo(torch.float32).eps*max(real.shape[-2:])
    if not bool(((valid>=0)&(valid<=1+tolerance)).all()):
        raise ValueError('Invalid geometric support values')
    if not bool(valid.sum()>0):
        raise ValueError('The valid video area must be nonempty')
    if energy_floor<=0 or query_batch<1:
        raise ValueError('Positive target-scale floor and query workspace required')
    with torch.autocast(real.device.type, enabled=False):
        spatial = _state_kl(predicted_clean, real, valid, spatial_radius=3,
                            temporal_radius=0, energy_floor=energy_floor, query_batch=query_batch)
        if real.shape[2]>2:
            # Causal VAE slice zero has a different temporal receptive field.
            # It remains in spatial/FM supervision, without equating it to a
            # later multi-frame latent state.
            temporal = _state_kl(predicted_clean[:, :, 1:], real[:, :, 1:], valid,
                spatial_radius=2, temporal_radius=2, energy_floor=energy_floor, query_batch=query_batch)
            process = (spatial+temporal)/2
        else:
            temporal = predicted_clean.sum()*0
            process = spatial
    return process, {'spatial_state': spatial, 'temporal_state': temporal}


def video_objective(prediction, task, real, valid, *, update, process_weight=.2,
                    process_warmup=32, physical_present=True, fine_tail=True):
    """FM/tail plus one process family; no rollout, order or source-cycle loss.

    A clean-state error is -sigma*(v_pred-v_target). Divide its second-order
    KL by sigma**2, rather than multiplying again by 4*sigma*(1-sigma).
    This removes the artificial small-noise loss scaling; it does not change
    physical execution, prediction amplitudes or the sampling schedule.
    The 0.2 coefficient has controlled-error support on two real latent crops;
    it is not calibrated full-model parameter-gradient or benchmark evidence.
    """
    if update<1 or process_warmup<1 or not math.isfinite(process_weight) or process_weight<0:
        raise ValueError('Invalid process training settings')
    generation, parts = full_video_objective(prediction, task, valid, fine_tail=fine_tail)
    process = generation.new_zeros(())
    raw_process = process
    state_parts = {'spatial_state': process, 'temporal_state': process}
    if physical_present and process_weight:
        sigma = task.frame_sigma[0]
        if not bool((task.frame_sigma==sigma).all()) or not 0<float(sigma)<1:
            raise ValueError('This process normalization uses ordinary uniform-noise training')
        # Algebraically x_sigma-sigma*v_pred, with exact equality to the real
        # target when v_pred==v_target. This avoids cancellation from the two
        # large noisy terms; it is still the final generated clean prediction.
        predicted_clean = real.detach().float()-sigma*(prediction.float()-task.target.float())
        raw_process, state_parts = process_loss(predicted_clean, real, valid)
        process = (raw_process/sigma.double().square()).float()
    weight = process_weight*min(1., update/process_warmup)
    weighted = weight*process
    total = generation+weighted
    if not bool(torch.isfinite(total)):
        raise FloatingPointError('Nonfinite generation/process loss')
    return total, dict(parts, generation=generation, raw_process=raw_process, process=process,
                       weighted_process=weighted, **state_parts)
