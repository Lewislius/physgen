"""Live evaluation must not change training RNG, modes, weights or gradients."""
from pathlib import Path
import json
import random
import sys

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.physical_content_r20i12.quality_preview import temporary_inference


def main():
    torch.manual_seed(121225)
    random.seed(121225)
    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Dropout(.4), torch.nn.Linear(8, 4))
    model.train()
    model[0].eval()
    for p in model.parameters():
        p.grad = torch.randn_like(p)
    before = {n:(p.detach().clone(), p.grad.clone(), p.requires_grad) for n,p in model.named_parameters()}
    modes = [m.training for m in model.modules()]
    rng, python_rng = torch.get_rng_state(), random.getstate()
    for fail in (False, True):
        try:
            with temporary_inference(model):
                assert all(not m.training for m in model.modules())
                assert not torch.is_grad_enabled()
                model(torch.randn(2,4)); random.random()
                if fail:
                    raise RuntimeError('Test exception-state restoration')
        except RuntimeError:
            assert fail
        assert [m.training for m in model.modules()] == modes
        assert torch.equal(torch.get_rng_state(), rng) and random.getstate() == python_rng
        for name,p in model.named_parameters():
            value, gradient, learned = before[name]
            assert torch.equal(p,value) and torch.equal(p.grad,gradient) and p.requires_grad==learned
    result = dict(passed=True, success_and_exception_restore_RNG=True,
        exact_mixed_module_modes_restored=True, parameters_and_gradients_unchanged=True,
        full_size_RGB_checked=False, efficacy_proven=False)
    path = ROOT/'experiments/physical_content_r20i12/reports/preview_state_check.json'
    path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    main()
