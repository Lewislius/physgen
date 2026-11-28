"""Counterexamples for the held temporal objective; no generation claims."""
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from joint_state import _pair_component, ordered_state_pair_loss
from process import _state_kl


def main():
    root = Path(__file__).resolve().parent
    torch.set_num_threads(2)
    torch.manual_seed(101)
    real = torch.randn(1, 4, 5, 3, 3)
    prediction = (real+.15*torch.randn_like(real)).requires_grad_(True)
    valid = torch.ones(3, 3)

    def cross_time(loss):
        gradient = torch.autograd.grad(loss, prediction, create_graph=True)[0]
        hessian = torch.autograd.grad(gradient[0, 0, 2, 1, 1], prediction)[0]
        return float(hessian[:, :, 3].abs().sum())

    old = _state_kl(prediction[:, :, 1:], real[:, :, 1:], valid,
                    spatial_radius=2, temporal_radius=2)
    old_cross = cross_time(old)
    new_cross = cross_time(ordered_state_pair_loss(prediction, real, valid))
    assert old_cross == 0 and new_cross > 1e-6
    exact = float(ordered_state_pair_loss(real, real, valid))
    assert abs(exact) < 1e-12
    support = valid.clone()
    support[0] = 0
    loss = ordered_state_pair_loss(prediction, real, support)
    gradient = torch.autograd.grad(loss, prediction)[0]
    assert float(gradient[:, :, :, 0].abs().max()) == 0

    # This rejected joint-only design can miss invented alternating errors.
    torch.manual_seed(11)
    static = torch.randn(1, 4, 1, 5, 5).expand(-1, -1, 5, -1, -1).clone()
    flicker = static.clone()
    error = torch.randn(1, 4, 1, 1)*.4
    for frame in range(1, 5):
        flicker[:, :, frame] += (-1)**frame*error
    support = torch.ones(5, 5)
    rejected = float(_pair_component(flicker, static, support))
    corrected = float(ordered_state_pair_loss(flicker, static, support))
    static_exact = float(ordered_state_pair_loss(static, static, support))
    assert abs(rejected) < 1e-12 and corrected > 1e-3 and abs(static_exact) < 1e-12

    config = json.loads((root/'candidate.json').read_text())
    sample = json.loads(Path(config['train']['sample_sequence']).read_text())['ids'][0]
    cache = Path(config['paths']['cache'])/'base/vae'/f'{sample}.pt'
    latent = torch.load(cache, map_location='cpu', weights_only=True)['latent'].float()
    height, width = latent.shape[-2:]
    crop = latent[:, :, :, height//2-4:height//2+5, width//2-4:width//2+5]
    support = torch.ones(crop.shape[-2:])
    variants = dict(exact=crop, erased=torch.zeros_like(crop),
        stalled=crop[:, :, :1].expand_as(crop), reversed=crop.flip(2))
    errors = {name: float(ordered_state_pair_loss(value, crop, support))
              for name, value in variants.items()}
    assert abs(errors['exact']) < 1e-12
    assert all(errors[name] > 0 for name in ('erased', 'stalled', 'reversed'))
    report = dict(scope='Objective-only, one real latent crop; no generated-video evidence',
        old_cross_time_hessian_l1=old_cross, revised_cross_time_hessian_l1=new_cross,
        exact_target_loss=exact, padding_gradient_zero=True,
        rejected_joint_only_static_flicker_loss=rejected,
        corrected_static_flicker_loss=corrected, static_exact_loss=static_exact,
        real_sample=sample, real_crop_shape=list(crop.shape), controlled_errors=errors,
        included_in_queued_snapshot=False, formal_training_started=False,
        reasoning_specificity_demonstrated=False)
    (root/'joint_state_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
