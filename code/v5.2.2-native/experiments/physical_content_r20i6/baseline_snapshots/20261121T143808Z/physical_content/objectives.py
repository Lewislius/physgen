"""Three objective families acting on the actual generation path."""
import torch
from .supervision import generation_loss
from .process_supervision import process_loss


def objective_terms(model, evidence, negative_evidence, sample, text, sigma, noise, update):
    cfg = model.cfg
    noisy = (1-sigma)*sample['latent']+sigma*noise
    content = model.prepare_content(evidence,text,negative_evidence)
    prediction,extra = model(noisy,sigma,content)
    generation,parts = generation_loss(prediction,noise,sample['latent'],sample['valid'],
                                       't2v',**cfg['loss']['generation'])
    state = generation.new_zeros(())
    state_parts = dict(spatial=state,temporal=state)
    if content['physical_present']:
        state,state_parts = process_loss(noisy-sigma*prediction,sample['latent'],sample['valid'],
            cell=cfg['loss']['state_cell'],energy_floor=cfg['loss']['state_energy_floor'])
    ramp = min(1.,update/cfg['loss']['auxiliary_warmup'])
    weighted_read = ramp*cfg['loss']['read_matching_weight']*extra['read_matching']
    weighted_state = ramp*cfg['loss']['process_weight']*4*sigma*(1-sigma)*state
    total = generation+weighted_read+weighted_state
    if not torch.isfinite(total):
        raise FloatingPointError('Nonfinite generation/read/process objective')
    output = dict(generation=generation,fm=parts['fm'],tail=parts['tail'],
        read_matching=extra['read_matching'],weighted_read=weighted_read,
        process=state,spatial_state=state_parts['spatial'],temporal_state=state_parts['temporal'],
        weighted_process=weighted_state)
    return total,output


def backward_micro(model, evidence, negative_evidence, sample, text, sigma, noise,
                   update, accumulation):
    total,output=objective_terms(model,evidence,negative_evidence,sample,text,sigma,noise,update)
    # During the frozen-backbone phase, joint-null samples have no active
    # trainable path. They still contribute to the fixed data/noise sequence.
    if total.requires_grad:
        (total/accumulation).backward()
    return {k:float(v.detach()) for k,v in output.items()}
