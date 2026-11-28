"""Numerical/identifiability checks, not evidence of improved video generation."""
import json
from pathlib import Path

import torch

from observable_relations import (default_offsets, relations, scaled_relation_error,
                                  spatial_bands, valid_mse)

torch.manual_seed(1172)
torch.set_num_threads(2)
dtype = torch.float64
z = torch.randn(2, 6, 6, 6, 8, dtype=dtype)
e = torch.randn_like(z).requires_grad_()
offsets = ((0, 0, 1), (1, 0, 0), (2, 1, -1), (4, -1, 1))
target, valid = relations(z, offsets)
report = {'scope': 'CPU synthetic algebra and blind-spot checks; no trained model',
          'default_relation_channels': len(default_offsets()), 'numeric': []}

for sigma in (0.5, 0.1, 1e-7, 0.0):
    expanded, mask = scaled_relation_error(z, e, torch.tensor(sigma, dtype=dtype), offsets)
    loss = valid_mse(expanded, mask)
    grad = torch.autograd.grad(loss, e, retain_graph=True)[0]
    row = {'sigma': sigma, 'loss': float(loss.detach()),
           'gradient_norm': float(grad.norm()), 'finite': bool(torch.isfinite(grad).all())}
    assert row['finite'] and row['gradient_norm'] > 0
    if sigma:
        pred, _ = relations(z + sigma*e, offsets)
        naive = (pred - target) / sigma
        difference = float((naive - expanded).abs().max().detach())
        row['expanded_vs_direct_max_error'] = difference
        assert difference < (1e-7 if sigma < 1e-6 else 1e-10)
        if sigma >= .1:
            direct_grad = torch.autograd.grad(valid_mse(naive, mask), e,
                                               retain_graph=True)[0]
            row['gradient_max_error'] = float((grad-direct_grad).abs().max())
            assert row['gradient_max_error'] < 1e-10
    report['numeric'].append(row)

# Pair losses couple temporal errors; ordinary elementwise FM has zero mixed derivative.
small = torch.tensor([1., 2.], dtype=dtype).reshape(1, 1, 2, 1, 1)
def coupled(v):
    err, mask = scaled_relation_error(small, v.reshape_as(small),
                                     torch.tensor(.5, dtype=dtype), ((1,0,0),), False)
    return valid_mse(err, mask)
hessian = torch.autograd.functional.hessian(coupled, torch.zeros(2, dtype=dtype))
report['cross_time_hessian'] = float(hessian[0,1])
assert report['cross_time_hessian'] != 0

# Important limitation: a common orthogonal channel rotation preserves all these products.
rotation, _ = torch.linalg.qr(torch.randn(6, 6, dtype=dtype))
rotated = torch.einsum('dc,bcthw->bdthw', rotation, z)
rot_rel, _ = relations(rotated, offsets)
report['blind_spot_common_channel_rotation'] = {
    'latent_mse': float((rotated-z).square().mean()),
    'relation_mse': float(valid_mse(rot_rel-target, valid)),
    'conclusion': 'relations cannot replace absolute native FM / signed detail supervision'}
assert report['blind_spot_common_channel_rotation']['latent_mse'] > 0.1
assert report['blind_spot_common_channel_rotation']['relation_mse'] < 1e-20

report['synthetic_corruptions'] = {}
for name, bad in [('erased', torch.zeros_like(z)),
                  ('frozen', z[:, :, :1].expand_as(z)),
                  ('reversed', z.flip(2)), ('wrong_structure', z.roll(1, 4))]:
    bad_rel, _ = relations(bad, offsets)
    value = float(valid_mse(bad_rel-target, valid))
    report['synthetic_corruptions'][name] = value
    assert value > 0

bands = spatial_bands(z)
parseval_error = abs(float(sum(b.square().sum() for b in bands) - z.square().sum()))
assert parseval_error < 1e-9
report['spatial_bands'] = {
    'parseval_error': parseval_error,
    'warning': 'uniform weights merely duplicate FM; only unequal frequency weighting changes the metric',
    'odd_border': 'explicitly rejected in prototype, not silently cropped'}

out = Path(__file__).with_name('observable_relation_checks.json')
out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
print(json.dumps(report, ensure_ascii=False, indent=2))
