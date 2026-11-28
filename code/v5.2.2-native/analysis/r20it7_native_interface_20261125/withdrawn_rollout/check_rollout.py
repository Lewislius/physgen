"""Check the new target and the actual guided-state gradient, not video quality."""
import json
from pathlib import Path
import sys

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]
from rollout import condition_schedule, fixed_parameter_prediction, shifted_sigmas, two_step_objective


class ToyPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.positive_weight = nn.Parameter(torch.tensor(.2))
        self.negative_weight = nn.Parameter(torch.tensor(.1))
        self.calls = []

    def forward(self, state, sigma, content, *, checkpointing=None):
        self.calls.append((content, state.detach().clone(), float(sigma)))
        weight = self.positive_weight if content == 'positive' else self.negative_weight
        return weight*state


class Oracle(nn.Module):
    def __init__(self, velocity):
        super().__init__()
        self.register_buffer('velocity', velocity)

    def forward(self, state, sigma, content, *, checkpointing=None):
        return self.velocity


def run():
    torch.manual_seed(72527)
    torch.set_num_threads(2)
    clean, noise = torch.randn(1, 3, 2, 3, 3), torch.randn(1, 3, 2, 3, 3)
    valid = torch.ones(3, 3)
    levels = shifted_sigmas()[25:28]
    oracle = Oracle(noise-clean)
    exact, _, evidence = two_step_objective(oracle, clean, noise, 'positive', 'negative', valid, levels,
                                           recompute=False, tail_weight=0)
    assert float(exact) < 1e-10
    torch.testing.assert_close(evidence['generated_endpoint'], evidence['target_endpoint'], atol=2e-6, rtol=1e-5)

    model = ToyPredictor()
    value, _, proof = two_step_objective(model, clean, noise, 'positive', 'negative', valid, levels,
                                        recompute=False, tail_weight=0)
    endpoint_error = ((proof['generated_endpoint']-proof['target_endpoint'])/(levels[-1]-levels[0])).square().mean()
    torch.testing.assert_close(value, endpoint_error, rtol=1e-5, atol=2e-6)
    # The second prediction must consume the generated first state.
    c0, u0, c1, u1 = model.calls
    initial = c0[1]
    expected_middle = initial + (levels[1]-levels[0])*(.1+5*(.2-.1))*initial
    torch.testing.assert_close(c1[1], expected_middle)
    torch.testing.assert_close(c1[1], u1[1])

    value.backward()
    actual_gradient = model.positive_weight.grad.detach().clone()
    assert model.negative_weight.grad is None
    # Compare to a literal graph in which the reference parameter is frozen
    # while the reference prediction still depends on the generated state.
    p = torch.tensor(.2, requires_grad=True)
    n = torch.tensor(.1)
    manual = initial
    for a, b in zip(levels[:-1], levels[1:]):
        manual = manual + (b-a)*(n*manual + 5*(p*manual-n*manual))
    manual_loss = ((manual-proof['target_endpoint'])/(levels[-1]-levels[0])).square().mean()
    manual_loss.backward()
    torch.testing.assert_close(actual_gradient, p.grad, rtol=1e-5, atol=2e-6)

    # Demonstrate why freezing the reference parameters with no_grad() is NOT
    # the same operation: it wrongly freezes the input-state derivative too.
    bad_p = torch.tensor(.2, requires_grad=True)
    bad = initial
    for a, b in zip(levels[:-1], levels[1:]):
        wrong_reference = (n*bad).detach()
        bad = bad + (b-a)*(wrong_reference+5*(bad_p*bad-wrong_reference))
    ((bad-proof['target_endpoint'])/(levels[-1]-levels[0])).square().mean().backward()
    wrong_gradient_error = float((bad_p.grad-p.grad).abs())
    assert wrong_gradient_error > 1e-5

    model2 = ToyPredictor()
    checkpointed, _, _ = two_step_objective(model2, clean, noise, 'positive', 'negative', valid, levels,
                                           recompute=True, tail_weight=0)
    checkpointed.backward()
    torch.testing.assert_close(model2.positive_weight.grad, actual_gradient, rtol=0, atol=0)
    assert model2.negative_weight.grad is None
    arms = condition_schedule()
    assert len(arms) == 1600 and arms.count('text_only') == 80
    assert arms[:800].count('text_only') == arms[800:].count('text_only') == 40
    assert arms == condition_schedule()

    report = {'status': 'objective_and_gradient_contract_passed',
              'scope': 'Analytic predictor checks, not trained video or full-Wan memory evidence',
              'oracle_objective': float(exact),
              'second_step_uses_generated_state': True,
              'unconditional_parameters_receive_direct_gradient': False,
              'unconditional_state_derivative_retained': True,
              'wrong_no_grad_gradient_error': wrong_gradient_error,
              'correct_gradient_error': float((actual_gradient-p.grad).abs()),
              'reference_checkpointing_gradient_error': 0.,
              'conditions': {'total': 1600, 'joint': 1520, 'text_only': 80, 'text_only_per_200_updates': 40},
              'video_time_segmentation': False, 'teacher_or_pc_reward': False,
              'training_submitted': False, 'quality_or_causality_improvement_proven': False}
    (HERE/'rollout_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    run()
