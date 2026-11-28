"""Architecture-decisive process-target checks, not a video-quality benchmark."""
import json
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT)]
from process_kernel import imq_secant_mmd, whole_video_process
from experiments.physical_content_r20i7.physical_content.data import TrainingData


def direct_mmd(x, u, c, sigma):
    y = x+sigma*u
    anchor = torch.exp(-.5*((c[:, None]-c[None])/.25).square().sum(-1))
    terms = []
    for width in (.5, 2., 8.):
        def k(a, b):
            return width/(width+(a[:, None]-b[None]).square().mean(-1))
        terms.append((anchor*(k(y, y)+k(x, x)-k(y, x)-k(x, y))).sum()/anchor.sum()/sigma**2)
    return torch.stack(terms).mean()


def main():
    torch.set_num_threads(2)
    torch.manual_seed(11725)
    report = dict(scope='Objective math and real training-cache probes only; no trained model or quality result',
                  math=[], real=[], architectural_limits=[])
    x = torch.randn(9, 12, dtype=torch.float64)
    u = torch.randn_like(x).requires_grad_()
    c = torch.rand(9, 3, dtype=torch.float64)
    for s in (1., .5, .1, 1e-3, 1e-7, 0.):
        value = imq_secant_mmd(x, u, c, s)
        g = torch.autograd.grad(value, u, retain_graph=True)[0]
        row = dict(sigma=s, value=float(value.detach()), gradient=float(g.norm()))
        assert torch.isfinite(g).all() and value >= 0 and g.norm() > 0
        if s >= 1e-3:
            direct = direct_mmd(x, u, c, s)
            gd = torch.autograd.grad(direct, u, retain_graph=True)[0]
            row.update(value_error=float((value-direct).abs().detach()), gradient_error=float((g-gd).abs().max()))
            torch.testing.assert_close(value, direct, rtol=2e-7, atol=2e-10)
            torch.testing.assert_close(g, gd, rtol=2e-7, atol=2e-10)
        report['math'].append(row)
    assert imq_secant_mmd(x, torch.zeros_like(x), c, .5) == 0
    # Opposite errors cannot hide in a static ordered-pair target.
    one = torch.randn(9, 6, dtype=torch.float64)
    static = torch.cat((one, one), -1)
    opposite = torch.cat((one, -one), -1)
    report['static_opposite_errors'] = float(imq_secant_mmd(static, opposite, c, .5))
    assert report['static_opposite_errors'] > 0
    # Unlike bilinear relation channels, this target is not invariant to a
    # common orthogonal change of the native latent channel coordinates.
    rotation, _ = torch.linalg.qr(torch.randn(12, 12, dtype=torch.float64))
    report['rotated_target'] = float(imq_secant_mmd(x, x@rotation-x, c, 1.))
    assert report['rotated_target'] > 0
    h = torch.autograd.functional.hessian(lambda v: imq_secant_mmd(x, v, c, .5), u.detach())
    report['mixed_time_hessian_max'] = float(h[:, :6, :, 6:].abs().max())
    assert report['mixed_time_hessian_max'] > 1e-8

    cfg = json.loads((ROOT/'experiments/physical_content_r20i7/configs/final400_1600_blk96.json').read_text())
    data = TrainingData(cfg)
    for index in (0, 127, 512, 1023):
        sample = data.get(index, device='cpu')
        real = sample['latent']
        valid, times = sample['valid'], sample['times']
        def loss_for(error, s):
            return whole_video_process(real, error, valid, times, s,
                generator=torch.Generator().manual_seed(11725), patches_per_time=4)
        row = dict(id=sample['id'], shape=list(real.shape), corruptions={}, noise_gradients=[])
        invalid = valid <= 0
        hidden_error = torch.zeros_like(real)
        hidden_error[..., invalid] = 50.
        assert loss_for(hidden_error, .5) == 0
        for name, bad in [('blank', torch.zeros_like(real)),
                          ('frozen', real[:, :, :1].expand_as(real)),
                          ('time_reverse', real.flip(2)),
                          ('channel_sign', -real),
                          ('spatial_blur', torch.nn.functional.avg_pool3d(real, (1,3,3), stride=1, padding=(0,1,1)))]:
            s = .5
            err = ((real-bad)/s).detach().requires_grad_()
            loss = loss_for(err, s)
            grad = torch.autograd.grad(loss, err)[0]
            row['corruptions'][name] = dict(value=float(loss.detach()), gradient=float(grad.norm()),
                dot_error_gradient=float((grad*err.detach()).sum()),
                descent_locally_reduces_paired_error=bool((grad*err).sum() > 0))
            assert torch.isfinite(grad).all() and loss > 0
        fixed_error = torch.randn_like(real)
        for s in (.5, .1, .001, 0.):
            err = fixed_error.clone().requires_grad_()
            loss, matched_mse = whole_video_process(real, err, valid, times, s,
                generator=torch.Generator().manual_seed(11725), patches_per_time=4,
                return_matched_mse=True)
            grad = torch.autograd.grad(loss, err, retain_graph=True)[0]
            same_support_grad = torch.autograd.grad(matched_mse, err)[0]
            fm_grad = 2*err/err.numel()
            row['noise_gradients'].append(dict(sigma=s, value=float(loss.detach()),
                gradient_ratio_to_fm=float(grad.norm()/fm_grad.norm()),
                gradient_cosine_to_fm=float(torch.nn.functional.cosine_similarity(grad.flatten(),fm_grad.flatten(),dim=0)),
                same_support_mse_gradient_ratio=float(grad.norm()/same_support_grad.norm()),
                same_support_mse_gradient_cosine=float(torch.nn.functional.cosine_similarity(grad.flatten(),same_support_grad.flatten(),dim=0))))
        report['real'].append(row)
    report['architectural_limits'] = [
        'A characteristic kernel removes the chosen finite-dimensional relation blind spot, not all ambiguities of a VAE.',
        'Observed-state tuple statistics do not supply physical laws or prove use of correct reasoning.',
        'Directional corruption tests do not prove actual denoising trajectory quality.',
        'A small spatial sample can have noisy gradients; formal weight is not chosen from loss magnitude alone.',
        'MMD is established prior art, not a new invention; only its particular role in the model is a candidate contribution.'
    ]
    (HERE/'process_kernel_checks.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
