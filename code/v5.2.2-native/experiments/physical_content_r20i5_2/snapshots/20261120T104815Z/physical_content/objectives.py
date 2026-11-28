"""Generation, IT3 route alignment, and actual generated-video state matching."""
import torch

from .supervision import generation_loss
from .process_supervision import observed_state_loss


def backward_micro(model, evidence, sample, text, sigma, noise,
                   route_weight, accumulation, *, physical_off=False):
    if physical_off and not any(p.requires_grad for p in model.wan.parameters()):
        raise ValueError('Text-only dropout requires the joint phase with trainable video LoRA')
    noisy = (1 - sigma) * sample['latent'] + sigma * noise
    if physical_off:
        with torch.no_grad():
            content, groups = model.prepare_content(evidence, text)
    else:
        content, groups = model.prepare_content(evidence, text)
    has_positive_condition = content['physical_present']
    if physical_off:
        content = dict(content, physical_present=False,
                       routing=torch.zeros_like(content['routing']),
                       execution=torch.zeros_like(content['execution']))
    valid_tokens = torch.nn.functional.avg_pool2d(
        sample['valid'][None, None], 2, 2)[0, 0]
    state_enabled = has_positive_condition and model.cfg['loss']['order_weight'] > 0
    prediction, _ = model.velocity(
        noisy, sample.get('first'), text, sigma, content, groups, sample['times'],
        valid=valid_tokens, physical_mode='off' if physical_off else 'normal')
    generation, parts = generation_loss(
        prediction, noise, sample['latent'], sample['valid'], model.task,
        **model.cfg['loss']['generation'])
    route = (prediction.new_zeros(()) if physical_off
             else model.enhancement.routing_fidelity(content['raw']))
    ordered_output = prediction.new_zeros(())
    state_parts = dict(order=ordered_output)
    if state_enabled:
        clean_prediction = noisy-sigma*prediction
        floor = model.cfg['loss']['state_energy_floor']
        ordered_output, state_parts = observed_state_loss(
            clean_prediction, sample['latent'], sample['valid'], cell=4,
            energy_floor=floor)
    order_weight = model.cfg['loss']['order_weight']*4*sigma*(1-sigma)
    weighted_order = order_weight*ordered_output
    objective = generation + route_weight * route + weighted_order
    if not torch.isfinite(objective):
        raise FloatingPointError('Nonfinite IT5 generation, route or state objective')
    (objective / accumulation).backward()
    value = content['raw']['execution'].detach().float()[0]
    normed = torch.nn.functional.normalize(value, dim=-1)
    n = len(value)
    native = content['raw']['native'].detach().float()[0]
    difference = value-native
    route_value = content['raw']['route'].detach().float()[0]
    specific = content['raw']['execute_specific'].detach().float()[0]
    shared = content['raw']['execute_shared'].detach().float()[0]
    write = (torch.stack(list(model.write_statistics.values())) if model.write_statistics
             else prediction.new_zeros(1))
    return dict(
        fm=float(parts['fm'].detach()),
        tail=float(parts['tail'].detach()),
        generation=float(generation.detach()),
        ordered_output=float(ordered_output.detach()),
        state_order=float(state_parts['order'].detach()),
        weighted_order=float(weighted_order.detach()),
        route=float(route.detach()),
        weighted_route=float(route_weight) * float(route.detach()),
        c_pair_cosine=float((normed.sum(0).square().sum() - n) / (n * (n - 1))),
        c_centered_energy=float(
            (value - value.mean(0)).square().sum() / value.square().sum().clamp_min(1e-20)),
        route_centered_energy=float(
            (route_value - route_value.mean(0)).square().sum()
            / route_value.square().sum().clamp_min(1e-20)),
        c_specific_ratio=float(
            specific.square().mean().sqrt()
            / shared.square().mean().sqrt().clamp_min(1e-20)),
        c_update_over_train_source_rms=float(difference.square().mean().sqrt()
                                            / model.enhancement.source_scale.clamp_min(1e-8)),
        write_relative_rms_mean=float(write.mean()),
        write_relative_rms_max=float(write.max()),
        first_frame_fm=float(
            ((prediction[:, :, :1] - (noise - sample['latent'])[:, :, :1])
             .square().mean()).detach()) if model.task == 't2v' else None,
    )
