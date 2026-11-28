"""Loss correctness and blind-spot checks; no generated-video quality claim."""
import json
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE)]
from process import process_loss, video_objective
from experiments.physical_content_r20i7.physical_content.objectives import flow_task


def run():
    torch.manual_seed(72527)
    torch.set_num_threads(2)
    target = torch.randn(1, 48, 5, 9, 10)
    valid = torch.ones(9, 10)
    valid[:, 0] = 0
    valid[:, -1] = .4
    exact = target.clone().requires_grad_()
    perfect, _ = process_loss(exact, target, valid)
    gradient = torch.autograd.grad(perfect, exact)[0]
    assert float(perfect) == 0
    assert float(gradient.abs().max()) < 2e-8

    bad = target+.3*torch.randn_like(target)
    losses, gradients = [], []
    for chunk in (31, 512):
        estimate = bad.clone().requires_grad_()
        value, _ = process_loss(estimate, target, valid, query_batch=chunk)
        grad = torch.autograd.grad(value, estimate)[0]
        assert bool(torch.isfinite(value)) and bool(torch.isfinite(grad).all())
        assert float(grad[..., 0].abs().max()) == 0
        losses.append(value.detach())
        gradients.append(grad)
    torch.testing.assert_close(losses[0], losses[1], rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(gradients[0], gradients[1], rtol=1e-4, atol=1e-8)
    toward_real = float((gradients[0]*(bad-target)).sum())
    assert toward_real > 0

    # Identical target states do not create an artificial progress margin.
    static = target[:, :, :1].expand_as(target).clone()
    assert float(process_loss(static, static, valid)[0]) == 0
    # Nor can a relation-only objective detect arbitrary errors when every
    # real key is identical. FM is required; never claim this fixes all errors.
    uniform = torch.zeros_like(target)
    relation_blind = float(process_loss(torch.ones_like(target), uniform, valid)[0])
    assert relation_blind == 0

    perturbations = {
        'erase': torch.zeros_like(target),
        'repeat_first_state': target[:, :, :1].expand_as(target),
        'reverse_later_states': torch.cat((target[:, :, :1], target[:, :, 1:].flip(2)), 2),
    }
    sensitivity = {k: float(process_loss(v, target, valid)[0]) for k, v in perturbations.items()}
    assert all(v>0 for v in sensitivity.values())
    # Existing FP32 overlap arithmetic can slightly exceed 1. This is not
    # invalid data and must not prevent the first actual training sample.
    rounded_support = valid.clone()
    rounded_support[rounded_support==1] += 1.6e-6
    rounded_loss = process_loss(bad, target, rounded_support)[0]
    torch.testing.assert_close(rounded_loss, losses[0], rtol=1e-5, atol=1e-7)

    noise = torch.randn_like(target)
    low_noise = {}
    for sigma in (.001, .1, .5, .999):
        task = flow_task(target, noise, sigma)
        prediction = (task.target+.3*torch.randn_like(target)).requires_grad_()
        value, parts = video_objective(prediction, task, target, valid, update=32)
        gp = torch.autograd.grad(parts['weighted_process'], prediction, retain_graph=True)[0]
        gg = torch.autograd.grad(parts['generation'], prediction)[0]
        assert bool(torch.isfinite(value)) and bool(torch.isfinite(gp).all())
        low_noise[str(sigma)] = {'raw_process': float(parts['raw_process'].detach()),
            'process': float(parts['process'].detach()),
            'output_gradient_ratio': float(gp.norm()/gg.norm())}
    # Controlled errors here have the same distribution. Loss gradients must
    # no longer disappear quadratically solely because sigma is small.
    assert low_noise['0.001']['output_gradient_ratio'] > .5*low_noise['0.5']['output_gradient_ratio']

    task = flow_task(target, noise, .5)
    _, empty = video_objective(task.target, task, target, valid, update=32, physical_present=False)
    assert float(empty['weighted_process']) == 0
    # A generic 7x7 neighbourhood of actual 48-channel latent states can span
    # all channels. This is a capacity check, not a claim about every real key.
    keys = target[0, :, 2, 1:8, 1:8].flatten(1).T
    rank = int(torch.linalg.matrix_rank(keys-keys.mean(0)))
    assert rank == 48

    report = {'status': 'process_cpu_checks_passed',
        'scope': 'Synthetic latent examples and exact loss/gradient checks; not visual benefit',
        'perfect_prediction_loss': float(perfect.detach()),
        'perfect_prediction_gradient_max': float(gradient.abs().max()),
        'target_directional_derivative': toward_real,
        'query_batch_output_and_gradient_equivalent': True,
        'padding_gradient_zero': True,
        'existing_fp32_support_rounding_accepted_without_modification': True,
        'static_video_not_forced_to_change': True,
        'uniform_target_relation_blind_spot': relation_blind,
        'possible_spatial_key_rank': rank,
        'sensitivity': sensitivity, 'noise_levels': low_noise,
        'losses': '0.8 FM + 0.2 tail + ramp32 * 0.2 * mean(spatial KL, temporal KL) / sigma**2',
        'additional_noise_multiplier': 'clean-state second-order loss normalized by sigma**2',
        'process_weight_calibrated_on_trained_full_model': False,
        'physical_causality_proven': False, 'training_submitted': False}
    (HERE/'process_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    run()
