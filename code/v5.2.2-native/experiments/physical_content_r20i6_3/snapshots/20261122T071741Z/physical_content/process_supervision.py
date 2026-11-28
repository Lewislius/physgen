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


def neighborhood_state_loss(estimate, target, support, shape, time_radius, energy_floor):
    """Same-index targets against nearby real state alternatives, not tracking.

Fixed geometric windows include every query time, including the final one.
Keeping the candidate set local prevents thousands of background keys from
diluting the distribution. Identical true states retain identical soft targets.
"""
    b, times, regions, d = target.shape
    rows, columns = shape
    if rows*columns != regions:
        raise ValueError('Region geometry lost its spatial indexing')
    t,y,x = torch.meshgrid(torch.arange(times,device=target.device),
        torch.arange(rows,device=target.device),torch.arange(columns,device=target.device),indexing='ij')
    flat = target.detach().float().reshape(b,times*regions,d)
    candidates, weights = [], []
    for dt in range(-time_radius,time_radius+1):
        for dy in (-1,0,1):
            for dx in (-1,0,1):
                ti,yi,xi=t+dt,y+dy,x+dx
                valid=(ti>=0)&(ti<times)&(yi>=0)&(yi<rows)&(xi>=0)&(xi<columns)
                location=yi.clamp(0,rows-1)*columns+xi.clamp(0,columns-1)
                indices=(ti.clamp(0,times-1)*regions+location).reshape(-1)
                candidates.append(flat.index_select(1,indices))
                weights.append((support[location]*valid).reshape(-1))
    keys=torch.stack(candidates,2)
    mass=torch.stack(weights,1)
    normalized=mass/mass.sum(-1,keepdim=True).clamp_min(1e-8)
    center=(keys*normalized[None,:,:,None]).sum(2,keepdim=True)
    centered=keys-center
    scale=((centered.square().mean(-1)+energy_floor*keys.square().mean(-1))
           *normalized[None]).sum(-1,keepdim=True).clamp_min(1e-6)
    query=estimate.float().reshape_as(flat)-center.squeeze(2)
    real_query=flat-center.squeeze(2)
    squared=centered.square().mean(-1)
    pred=(2*torch.einsum('bnd,bnkd->bnk',query,centered)/d-squared)/scale
    truth=(2*torch.einsum('bnd,bnkd->bnk',real_query,centered)/d-squared)/scale
    bias=mass.clamp_min(1e-30).log()[None]
    p,q=(pred+bias).log_softmax(-1),(truth+bias).log_softmax(-1)
    error=(q.exp()*(q-p)).sum(-1)
    query_mass=support.repeat(times)
    return (error*query_mass[None]).sum()/query_mass.sum().clamp_min(1e-8)/b


def process_loss(predicted_clean, real, valid, cell=4, energy_floor=.02):
    if predicted_clean.shape != real.shape:
        raise ValueError('Predicted/real video must have identical geometry')
    # Finer spatial descriptors retain every C*2*2 component (no spatial
    # average). Each predicted query is anchored to its true SAME-position row.
    fine_cell = max(1, cell//2)
    fine_predicted, fine_support = pack_regions(predicted_clean, valid, fine_cell)
    fine_target, _ = pack_regions(real.detach(), valid, fine_cell)
    shape=lambda c:((real.shape[-2]+c-1)//c,(real.shape[-1]+c-1)//c)
    spatial = neighborhood_state_loss(fine_predicted,fine_target,fine_support,
        shape(fine_cell),0,energy_floor)
    predicted, support = pack_regions(predicted_clean, valid, cell)
    target, _ = pack_regions(real.detach(), valid, cell)
    # Joint space-time neighborhood rather than a fixed-pixel time distribution.
    # This includes relations to other spatial cells without tracks or masks.
    # Queries remain indexed by true (time, position), including the final time.
    # Equal/repeated real states have equal soft targets; no false progress
    # margin for static or cyclic videos. First causal-VAE slice is spatial-only.
    if real.shape[2] > 2:
        temporal = neighborhood_state_loss(predicted[:,1:],target[:,1:],support,
            shape(cell),2,energy_floor)
    else:
        temporal = predicted.sum()*0
    return (spatial+temporal)/2, dict(spatial=spatial, temporal=temporal)
