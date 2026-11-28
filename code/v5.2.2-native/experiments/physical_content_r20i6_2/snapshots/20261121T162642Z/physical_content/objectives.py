"""Two objective families; no wrong-condition score or auxiliary decoder."""
import torch
from .supervision import generation_loss
from .process_supervision import process_loss


def objective_terms(model, evidence, sample, text, sigma, noise, update, *, caption_present=True):
    cfg = model.cfg
    noisy = (1-sigma)*sample['latent']+sigma*noise
    content = model.prepare_content(evidence,text,caption_present=caption_present,
        semantic_text=sample['text'] if not caption_present else None)
    prediction,extra = model(noisy,sigma,content)
    generation,parts = generation_loss(prediction,noise,sample['latent'],sample['valid'],
                                       't2v',**cfg['loss']['generation'])
    state = generation.new_zeros(())
    state_parts = dict(spatial=state,temporal=state)
    if content['physical_present']:
        state,state_parts = process_loss(noisy-sigma*prediction,sample['latent'],sample['valid'],
            cell=cfg['loss']['state_cell'],energy_floor=cfg['loss']['state_energy_floor'])
    ramp = min(1.,update/cfg['loss']['auxiliary_warmup'])
    weighted_state = ramp*cfg['loss']['process_weight']*4*sigma*(1-sigma)*state
    total = generation+weighted_state
    if not torch.isfinite(total):
        raise FloatingPointError('Nonfinite generation/process objective')
    output = dict(generation=generation,fm=parts['fm'],tail=parts['tail'],
        process=state,spatial_state=state_parts['spatial'],temporal_state=state_parts['temporal'],
        weighted_process=weighted_state)
    return total,output


def backward_micro(model, evidence, sample, text, sigma, noise,
                   update, accumulation, *, caption_present=True):
    # Correct-reasoning-only examples train the NEW semantic/physical modules.
    # Do not teach the shared backbone LoRA to compensate for missing native
    # text values. Preserve accumulated gradients from ordinary examples.
    changed=[]
    if not caption_present and any(str(s).strip() for s in evidence.get('relations',[])):
        changed=[p for p in model.wan.parameters() if p.requires_grad]
        for p in changed:p.requires_grad_(False)
    try:
        total,output=objective_terms(model,evidence,sample,text,sigma,noise,update,
                                     caption_present=caption_present)
        if total.requires_grad:
            (total/accumulation).backward()
    finally:
        for p in changed:p.requires_grad_(True)
    return {k:float(v.detach()) for k,v in output.items()}
