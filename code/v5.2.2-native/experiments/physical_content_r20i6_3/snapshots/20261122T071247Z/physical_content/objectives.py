"""Generation and local state relations; no extra order or endpoint objective."""
import torch
from .supervision import generation_loss
from .process_supervision import process_loss


def objective_terms(model,evidence,sample,text,sigma,noise,update,*,caption_present=True,physical_present=None):
    cfg=model.cfg;noisy=(1-sigma)*sample['latent']+sigma*noise
    content=model.prepare_content(evidence,text,caption_present=caption_present,
        physical_present=physical_present,video_times=sample['times'])
    prediction,extra=model(noisy,sigma,content)
    generation,parts=generation_loss(prediction,noise,sample['latent'],sample['valid'],'t2v',**cfg['loss']['generation'])
    state=generation.new_zeros(());state_parts=dict(spatial=state,temporal=state)
    if content['physical_present']:
        estimate=noisy-sigma*prediction
        state,state_parts=process_loss(estimate,sample['latent'],sample['valid'],
            cell=cfg['loss']['state_cell'],energy_floor=cfg['loss']['state_energy_floor'])
    weight=min(1.,update/cfg['loss']['auxiliary_warmup'])*4*sigma*(1-sigma)
    weighted_state=weight*cfg['loss']['process_weight']*state
    total=generation+weighted_state
    if not torch.isfinite(total):raise FloatingPointError('Nonfinite IT6.3 objective')
    return total,dict(generation=generation,**parts,process=state,spatial_state=state_parts['spatial'],
        temporal_state=state_parts['temporal'],weighted_process=weighted_state,
        detail_relative=extra['detail_relative'],
        **{f'physical_operand_relative_{depth}':value for depth,value in extra['physical_operand_relative'].items()})


def backward_micro(model,evidence,sample,text,sigma,noise,update,accumulation,*,caption_present=True,physical_present=None):
    total,terms=objective_terms(model,evidence,sample,text,sigma,noise,update,
        caption_present=caption_present,physical_present=physical_present)
    if total.requires_grad:(total/accumulation).backward()
    return {k:float(v.detach()) for k,v in terms.items()}
