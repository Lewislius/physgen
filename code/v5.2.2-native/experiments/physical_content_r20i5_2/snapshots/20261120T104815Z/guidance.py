"""Separate text and physical guidance, using the actual complete model outputs."""
import math


def combine(negative, text_only, physical, text_scale, physical_scale):
    return negative + text_scale*(text_only-negative) + physical_scale*(physical-text_only)


def description(scale=5.0, task='t2v', physical_scale=1.0):
    return dict(kind='three_arm_separate_physical_cfg', scale=float(scale),
                physical_scale=float(physical_scale),
                formula=f'v = vn + {float(scale):g}*(v0-vn) + {float(physical_scale):g}*(vC-v0)',
                negative='null native text; physical blocks disabled',
                text_only='own native text; physical blocks disabled',
                positive='own native text and physical evidence',
                task=task, separate_physical_guidance=True)


def guided_velocity(model, x, first, positive_text, negative_text, sigma,
                    content, groups, null_content, null_groups, times, *,
                    text_scale=5.0, physical_scale=1.0, physical_mode='normal',
                    statistics=None):
    if not math.isfinite(physical_scale) or physical_scale < 0:
        raise ValueError('Physical guidance must be finite and nonnegative')
    vn, _ = model.velocity(x, first, negative_text, sigma, null_content,
                           null_groups, times, physical_mode='off')
    v0, _ = model.velocity(x, first, positive_text, sigma, content,
                           groups, times, physical_mode='off')
    if physical_scale == 0 or physical_mode == 'off' or not content.get('physical_present', True):
        return vn+text_scale*(v0-vn)
    vc, _ = model.velocity(x, first, positive_text, sigma, content,
                           groups, times, physical_mode=physical_mode)
    if statistics is not None:
        import torch
        with torch.no_grad():
            delta = (vc-v0).float()
            native_guided = (vn+text_scale*(v0-vn)).float()
            relative = delta.square().mean().sqrt()/native_guided.square().mean().sqrt().clamp_min(1e-8)
            statistics.append(dict(sigma=float(sigma),
                physical_delta_over_text_guided_rms=float(relative),
                actual_scaled_physical_ratio=float(physical_scale*relative),
                old_cfg5_physical_ratio_at_same_state=float(5*relative)))
    return combine(vn, v0, vc, text_scale, physical_scale)
