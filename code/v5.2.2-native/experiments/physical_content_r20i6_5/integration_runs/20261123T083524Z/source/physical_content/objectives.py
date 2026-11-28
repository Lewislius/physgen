"""Two objective groups, both acting on the same sampled generation forward."""
import torch
from .supervision import generation_loss
from .process_supervision import process_loss
from .structural_route import patch_target


def process_noise_weight(sigma,cfg):
    """Express clean-state curvature in velocity-error units at every noise level.

    x_hat0 = x0 - sigma * velocity_error, so a smooth state loss shrinks
    quadratically in sigma even for unchanged velocity error. Reference sigma
    fixes its units without introducing a residual schedule or extra loss.
    """
    if sigma.numel()!=1 or not bool(torch.isfinite(sigma)) or not 0<float(sigma)<=1:
        raise ValueError('Process normalization requires one sigma in (0,1]')
    if cfg['process_noise_weighting']!='velocity_units':
        raise ValueError('Unknown process-noise normalization')
    reference=float(cfg['process_reference_sigma'])
    if not 0<reference<=1:
        raise ValueError('Reference sigma must be in (0,1]')
    return (reference/sigma.float()).square()


def objective_terms(model, evidence, sample, text, sigma, noise, update):
    cfg = model.cfg['loss']
    noisy = (1-sigma)*sample['latent']+sigma*noise
    content = model.prepare_content(evidence, text, video_times=sample['times'])
    route_weight=float(cfg['route_structure_weight'])
    if route_weight<0:
        raise ValueError('Spatial candidate weight must be nonnegative')
    if route_weight and not model.spatial_only_layers:
        raise ValueError('No spatial-only executor exists for the experimental appearance target')
    target=(patch_target(sample['latent'],sample['valid'],model.wan.patch_size)
            if route_weight and content['physical_present'] else None)
    prediction, extra = model(noisy, sigma, content,supervision=target)
    generation, terms = generation_loss(prediction, noise, sample['latent'], sample['valid'],
                                        't2v', **cfg['generation'])
    process = generation.new_zeros(())
    parts = {k:process for k in ('spatial_state', 'temporal_pair', 'spatial_relation', 'state_kl')}
    if content['physical_present']:
        process, parts = process_loss(noisy-sigma*prediction, sample['latent'], sample['valid'],
            spatial_cell=cfg['spatial_cell'], temporal_cell=cfg['temporal_cell'],
            temporal_gaps=cfg['temporal_gaps'], relation_cells=cfg['relation_cells'],
            query_chunk=cfg['state_query_chunk'], energy_floor=cfg['state_energy_floor'],
            spatial_weight=cfg['spatial_weight'],temporal_weight=cfg['temporal_weight'],
            relation_weight=cfg['relation_weight'])
    ramp = min(1., update/cfg['auxiliary_warmup'])
    weighted = ramp*cfg['process_weight']*process_noise_weight(sigma,cfg)*process
    weighted_structure=ramp*route_weight*4*sigma*(1-sigma)*extra['route_structure']
    total = generation+weighted+weighted_structure
    if not bool(torch.isfinite(total)):
        raise FloatingPointError('Nonfinite generation/process objective')
    diagnostics = {}
    for depth, values in extra['writes'].items():
        diagnostics.update({f'layer{depth}_{key}':value for key, value in values.items()})
    return total, dict(generation=generation, fm=terms['fm'], tail=terms['tail'],
                      process=process, weighted_process=weighted,
                      experimental_spatial_route=extra['route_structure'],
                      weighted_experimental_spatial_route=weighted_structure,**parts, **diagnostics)


def backward_objectives(model,total,terms,accumulation):
    """FM/tail trains generation; extra process gradients train physical paths.

    Only parameter destinations differ. There is one forward, no detached video
    approximation and no wrong-condition target. During phase one the ordinary
    sum is equivalent, since native adapters are frozen already.
    """
    if accumulation<=0:raise ValueError('Positive gradient accumulation required')
    scope=model.cfg['loss']['process_gradient_scope']
    if scope not in ('physical_branch','all_trainable'):
        raise ValueError('Unknown process-gradient ownership')
    native_trainable=any(p.requires_grad for p in model.wan.parameters())
    if scope=='all_trainable' or not native_trainable:
        if total.requires_grad:(total/accumulation).backward()
        return
    physical=tuple(p for n,p in model.named_parameters() if p.requires_grad and not n.startswith('wan.'))
    cfg=model.cfg['loss']
    process_active=cfg['process_weight']>0 and terms['process'].requires_grad
    spatial_active=cfg['route_structure_weight']>0 and terms['experimental_spatial_route'].requires_grad
    if process_active or spatial_active:
        auxiliary=terms['weighted_process']+terms['weighted_experimental_spatial_route']
        # inputs= limits leaf gradient accumulation, not the forward computation.
        torch.autograd.backward(auxiliary/accumulation,inputs=physical,retain_graph=True)
    if terms['generation'].requires_grad:
        (terms['generation']/accumulation).backward()


def backward_micro(model, evidence, sample, text, sigma, noise, update, accumulation):
    total, terms = objective_terms(model, evidence, sample, text, sigma, noise, update)
    backward_objectives(model,total,terms,accumulation)
    return {key:float(value.detach()) for key, value in terms.items()}
