"""Generation, local state relation and matched-time order; no pooled-C target."""
import torch
from .supervision import generation_loss
from .process_supervision import process_loss,pack_regions


def ordered_state_loss(predicted,real,valid,cell=4,offsets=(2,4),margin=.2,energy_floor=.02):
    # Fixed time index, full region descriptor; no tracks or frame derivative.
    pred,support=pack_regions(predicted[:,:,1:],valid,cell)
    truth,_=pack_regions(real.detach()[:,:,1:],valid,cell)
    if pred.shape[1]<2:return pred.sum()*0
    base_energy=truth.square().mean().clamp_min(1e-6)
    scale=truth.square().mean(-1).clamp_min(energy_floor*base_energy).clamp_min(1e-6)
    terms=[]
    for k in offsets:
        if k<=0:raise ValueError('Order offsets must be positive')
        if k>=pred.shape[1]:continue
        for src,dst in ((slice(None,-k),slice(k,None)),(slice(k,None),slice(None,-k))):
            own=truth[:,src];other=truth[:,dst];estimate=pred[:,src]
            distance=(own-other).square().mean(-1)
            positive=(estimate-own).square().mean(-1)
            negative=(estimate-other).square().mean(-1)
            error=(positive-negative+margin*distance).relu()/scale[:,src]
            terms.append((error*support[None,None]).sum()/(support.sum()*error.shape[0]*error.shape[1]).clamp_min(1))
    return torch.stack(terms).mean() if terms else pred.sum()*0


def objective_terms(model,evidence,sample,text,sigma,noise,update,*,caption_present=True,physical_present=None):
    cfg=model.cfg;noisy=(1-sigma)*sample['latent']+sigma*noise
    content=model.prepare_content(evidence,text,caption_present=caption_present,
        physical_present=physical_present,video_times=sample['times'])
    prediction,extra=model(noisy,sigma,content)
    generation,parts=generation_loss(prediction,noise,sample['latent'],sample['valid'],'t2v',**cfg['loss']['generation'])
    state=order=generation.new_zeros(());state_parts=dict(spatial=state,temporal=state)
    if content['physical_present']:
        estimate=noisy-sigma*prediction
        state,state_parts=process_loss(estimate,sample['latent'],sample['valid'],
            cell=cfg['loss']['state_cell'],energy_floor=cfg['loss']['state_energy_floor'])
        order=ordered_state_loss(estimate,sample['latent'],sample['valid'],
            cell=cfg['loss']['state_cell'],offsets=cfg['loss']['order_offsets'],margin=cfg['loss']['order_margin'],
            energy_floor=cfg['loss']['state_energy_floor'])
    weight=min(1.,update/cfg['loss']['auxiliary_warmup'])*4*sigma*(1-sigma)
    weighted_state=weight*cfg['loss']['process_weight']*state
    weighted_order=weight*cfg['loss']['order_weight']*order
    total=generation+weighted_state+weighted_order
    if not torch.isfinite(total):raise FloatingPointError('Nonfinite IT6.3 objective')
    return total,dict(generation=generation,**parts,process=state,spatial_state=state_parts['spatial'],
        temporal_state=state_parts['temporal'],order=order,weighted_process=weighted_state,weighted_order=weighted_order,
        detail_relative=extra['detail_relative'],
        **{f'physical_residual_relative_{depth}':value for depth,value in extra['physical_residual_relative'].items()})


def backward_micro(model,evidence,sample,text,sigma,noise,update,accumulation,*,caption_present=True,physical_present=None):
    total,terms=objective_terms(model,evidence,sample,text,sigma,noise,update,
        caption_present=caption_present,physical_present=physical_present)
    if total.requires_grad:(total/accumulation).backward()
    return {k:float(v.detach()) for k,v in terms.items()}
