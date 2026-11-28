"""One real-video generation objective; source statistics add no training loss."""
import torch

from .supervision import generation_loss
from .process_supervision import ordered_state_loss, spatial_structure_loss


def backward_micro(model, evidence, sample, text, sigma, noise,
                   route_weight, accumulation):
    noisy = (1 - sigma) * sample['latent'] + sigma * noise
    content, groups = model.prepare_content(evidence, text)
    valid_tokens = torch.nn.functional.avg_pool2d(
        sample['valid'][None, None], 2, 2)[0, 0]
    prediction, process = model.velocity(
        noisy, sample.get('first'), text, sigma, content, groups, sample['times'],
        valid=valid_tokens, return_process=content['physical_present'])
    generation, parts = generation_loss(
        prediction, noise, sample['latent'], sample['valid'], model.task,
        **model.cfg['loss']['generation'])
    route = model.enhancement.routing_fidelity(content['raw'])
    ordered_output = ordered_process = structure = prediction.new_zeros(())
    if content['physical_present']:
        clean_prediction = noisy-sigma*prediction
        floor = model.cfg['loss']['state_energy_floor']
        ordered_output = ordered_state_loss(clean_prediction, sample['latent'],
                                           sample['valid'], cell=4, energy_floor=floor)
        structure = spatial_structure_loss(clean_prediction, sample['latent'], sample['valid'])
        with torch.no_grad():
            # Official patch embedding expands the real VAE patch to Wan width.
            true_process = model.wan.patch_embedding(sample['latent']).float()
        if process is None:
            raise ValueError("The supervised process state must come from actual physical execution")
        ordered_process = ordered_state_loss(process, true_process, valid_tokens,
                                            cell=4, energy_floor=floor)
    order_weight = model.cfg['loss']['order_weight']*4*sigma*(1-sigma)
    structure_weight = model.cfg['loss']['structure_weight']*(1-sigma)
    weighted_order = order_weight*(ordered_output+ordered_process)/2
    weighted_structure = structure_weight*structure
    objective = generation + route_weight * route + weighted_order + weighted_structure
    if not torch.isfinite(objective):
        raise FloatingPointError('Nonfinite NoChunks generation/route objective')
    (objective / accumulation).backward()
    value = content['raw']['execution'].detach().float()[0]
    normed = torch.nn.functional.normalize(value, dim=-1)
    n = len(value)
    native = content['raw']['native'].detach().float()[0]
    difference = value-native
    route_value = content['raw']['route'].detach().float()[0]
    specific = content['raw']['execute_specific'].detach().float()[0]
    shared = content['raw']['execute_shared'].detach().float()[0]
    write = torch.stack(list(model.write_statistics.values()))
    return dict(
        fm=float(parts['fm'].detach()),
        tail=float(parts['tail'].detach()),
        generation=float(generation.detach()),
        ordered_output=float(ordered_output.detach()),
        ordered_process=float(ordered_process.detach()),
        structure=float(structure.detach()),
        weighted_order=float(weighted_order.detach()),
        weighted_structure=float(weighted_structure.detach()),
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
