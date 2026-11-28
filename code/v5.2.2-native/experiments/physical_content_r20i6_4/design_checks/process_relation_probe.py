"""Small CPU check of the proposed ordered-pair KL, not a video-quality test.

No model, GPU, generated sample, or benchmark score is used here. The explicit
loops are a design reference; they are not the eventual full-video GPU kernel.
"""
import json
from pathlib import Path

import torch


def pair_kl(estimate, target, gaps=(1, 2, 4, 8)):
    """[time, height, width, channels], with full ordered state pairs."""
    target = target.detach()
    t_count, height, width, channels = target.shape
    by_gap = []
    for gap in gaps:
        terms = []
        for t in range(1, t_count-gap):
            starts = range(max(1, t-2), min(t_count-gap, t+3))
            for y in range(height):
                for x in range(width):
                    keys = torch.stack([
                        torch.cat((target[u, yy, xx], target[u+gap, yy, xx]))
                        for u in starts
                        for yy in range(max(0, y-1), min(height, y+2))
                        for xx in range(max(0, x-1), min(width, x+2))])
                    query = torch.cat((estimate[t, y, x], estimate[t+gap, y, x]))
                    truth = torch.cat((target[t, y, x], target[t+gap, y, x]))
                    center = keys.mean(0, keepdim=True)
                    centered = keys-center
                    scale = (centered.square().mean()
                             + .02*keys.square().mean()).clamp_min(1e-6)
                    pred_logits = (2*((query-center[0])@centered.T)/(2*channels)
                                   -centered.square().mean(-1))/scale
                    true_logits = (2*((truth-center[0])@centered.T)/(2*channels)
                                   -centered.square().mean(-1))/scale
                    logp, logq = pred_logits.log_softmax(-1), true_logits.log_softmax(-1)
                    terms.append((logq.exp()*(logq-logp)).sum())
        if terms:
            by_gap.append(torch.stack(terms).mean())
    return torch.stack(by_gap).mean() if by_gap else estimate.sum()*0


def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    # Orthogonal frame states have identical unordered Gram matrices after
    # reversal. An ordered reference still distinguishes their time indices.
    target = torch.eye(12, dtype=torch.float64)[:, None, None].expand(-1, 2, 2, -1).clone()
    reverse = target.flip(0)
    a, b = target[:, 0, 0], reverse[:, 0, 0]
    gram_reverse_error = ((a@a.T-b@b.T)**2).mean().item()
    stalled = target.clone()
    stalled[6:] = target[5]
    static = torch.randn(1, 2, 2, 12, dtype=torch.float64).repeat(12, 1, 1, 1)
    periodic = target[:3].repeat(4, 1, 1, 1)
    cases = {
        'exact': (target, target),
        'reversed': (reverse, target),
        'stalled': (stalled, target),
        'static_exact': (static, static),
        'periodic_exact': (periodic, periodic),
        'zero_estimate': (torch.zeros_like(target), target),
    }
    results = {}
    for name, (estimate, real) in cases.items():
        estimate = estimate.clone().requires_grad_(True)
        loss = pair_kl(estimate, real)
        gradient, = torch.autograd.grad(loss, estimate)
        after = pair_kl(estimate.detach()-.01*gradient, real)
        results[name] = {
            'loss': loss.item(),
            'finite_gradient': bool(torch.isfinite(gradient).all()),
            'gradient_norm': gradient.norm().item(),
            'gradient_dot_error': (gradient*(estimate-real)).sum().item(),
            'loss_after_small_gradient_step': after.item(),
        }
    assert gram_reverse_error == 0
    for name in ('exact', 'static_exact', 'periodic_exact'):
        assert abs(results[name]['loss']) < 1e-12
    for name in ('reversed', 'stalled', 'zero_estimate'):
        assert results[name]['loss'] > 0
        assert results[name]['finite_gradient']
        assert results[name]['gradient_dot_error'] > 0
        assert results[name]['loss_after_small_gradient_step'] < results[name]['loss']
    report = {
        'scope': 'CPU synthetic algebra/gradient check only; not physics or quality evidence',
        'symmetric_gram_reversal_error': gram_reverse_error,
        'ordered_pair_kl': results,
        'passed': True,
        'limitation': 'Existing indexed state KL can also detect this reversal; this probe does not establish superiority over it.',
    }
    path = Path(__file__).resolve().parents[1]/'reports/process_relation_probe.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
