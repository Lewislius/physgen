"""Small real-cache objective probes, no video model or formal evaluation."""
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE)]
from objectives import video_objective
from experiments.physical_content_r20i7.physical_content.data import TrainingData
from experiments.physical_content_r20i7.physical_content.objectives import flow_task


def main():
    torch.set_num_threads(4)
    torch.manual_seed(112530)
    cfg = json.loads((ROOT/'experiments/physical_content_r20i7/runs/fresh400_1600_blk96_20261124T114241Z/config.json').read_text())
    data = TrainingData(cfg)
    results = []
    for index in (0, 199):
        sample = data.get(index, device='cpu')
        original = sample['latent']
        y, x = (original.shape[-2]-11)//2, (original.shape[-1]-11)//2
        real = original[..., y:y+11, x:x+11].contiguous()
        valid = sample['valid'][y:y+11, x:x+11].contiguous()
        blurred = F.avg_pool2d(real[0].transpose(0, 1), 3, stride=1, padding=1).transpose(0, 1)[None]
        errors = dict(erased=torch.zeros_like(real),
                      stalled=real[:, :, :1].expand_as(real), blurred=blurred)
        cases = []
        for name, estimate in errors.items():
            task = flow_task(real, torch.randn_like(real), .5)
            prediction = (task.target+(real-estimate)/.5).detach().requires_grad_(True)
            _, terms = video_objective(prediction, task, real, valid, update=32)
            gradient = torch.autograd.grad(terms['weighted_process'], prediction)[0]
            residual = prediction.detach()-task.target
            inward = float((gradient*residual).sum())
            assert float(terms['process'].detach()) > 0 and inward > 0
            cases.append(dict(perturbation=name, process=float(terms['process'].detach()),
                              process_gradient_toward_real_dot=inward))
        # Equal FM residual across sigma isolates the artificial noise scaling.
        residual = .1*torch.randn_like(real)
        scales = []
        for sigma in (.001, .1, .5):
            task = flow_task(real, torch.randn_like(real), sigma)
            prediction = (task.target+residual).detach().requires_grad_(True)
            _, terms = video_objective(prediction, task, real, valid, update=32)
            gp = torch.autograd.grad(terms['weighted_process'], prediction, retain_graph=True)[0]
            gg = torch.autograd.grad(terms['generation'], prediction)[0]
            scales.append(dict(sigma=sigma, process=float(terms['process'].detach()),
                output_gradient_ratio=float(gp.norm()/gg.norm())))
        results.append(dict(id=sample['id'], source_full_shape=list(original.shape),
                            crop_shape=list(real.shape), error_checks=cases, noise_scales=scales))
    report = dict(scope='Two ORIGINAL1600 cached training videos; all time slices, central 11x11 latent crop, controlled errors; no generated-video or model-parameter-gradient evidence',
                  process_weight=.1, results=results, quality_or_PC_SA_gain_proven=False,
                  formal_training_submitted=False)
    (HERE/'real_process_report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
