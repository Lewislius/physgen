"""Two objective groups, both acting on the same sampled generation forward."""
import torch
from .supervision import generation_loss
from .process_supervision import process_loss


def objective_terms(model, evidence, sample, text, sigma, noise, update):
    cfg = model.cfg['loss']
    noisy = (1-sigma)*sample['latent']+sigma*noise
    content = model.prepare_content(evidence, text, video_times=sample['times'])
    prediction, extra = model(noisy, sigma, content)
    generation, terms = generation_loss(prediction, noise, sample['latent'], sample['valid'],
                                        't2v', **cfg['generation'])
    process = generation.new_zeros(())
    parts = {k:process for k in ('spatial_state', 'temporal_pair', 'spatial_relation', 'state_kl')}
    if content['physical_present']:
        process, parts = process_loss(noisy-sigma*prediction, sample['latent'], sample['valid'],
            spatial_cell=cfg['spatial_cell'], temporal_cell=cfg['temporal_cell'],
            temporal_gaps=cfg['temporal_gaps'], relation_cells=cfg['relation_cells'],
            query_chunk=cfg['state_query_chunk'], energy_floor=cfg['state_energy_floor'],
            kl_weight=cfg['kl_weight'], relation_weight=cfg['relation_weight'])
    ramp = min(1., update/cfg['auxiliary_warmup'])
    weighted = ramp*cfg['process_weight']*4*sigma*(1-sigma)*process
    total = generation+weighted
    if not bool(torch.isfinite(total)):
        raise FloatingPointError('Nonfinite generation/process objective')
    diagnostics = {}
    for depth, values in extra['writes'].items():
        diagnostics.update({f'layer{depth}_{key}':value for key, value in values.items()})
    return total, dict(generation=generation, fm=terms['fm'], tail=terms['tail'],
                      process=process, weighted_process=weighted, **parts, **diagnostics)


def backward_micro(model, evidence, sample, text, sigma, noise, update, accumulation):
    total, terms = objective_terms(model, evidence, sample, text, sigma, noise, update)
    if total.requires_grad:
        (total/accumulation).backward()
    return {key:float(value.detach()) for key, value in terms.items()}
