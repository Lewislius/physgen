"""Bounded output-gradient check on four existing real latents, not video evaluation."""
import json
from pathlib import Path
import sys
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import bootstrap
from physical_content.data import TrainingData
from physical_content.process_supervision import process_loss
from physical_content.supervision import generation_loss


def main():
    torch.set_num_threads(4);torch.manual_seed(6206)
    cfg=json.loads((ROOT/'configs/r20it6.json').read_text())
    data=TrainingData(cfg);rows=[]
    for index in (0,400,800,1200):
        sample=data.get(index,'cpu');real=sample['latent'];valid=sample['valid']
        noise=torch.randn_like(real)
        stalled=real.clone();stalled[:,:,12:]=real[:,:,11:12]
        flat=real.mean((-2,-1),keepdim=True).expand_as(real)
        softened=F.avg_pool3d(real,(1,3,3),stride=1,padding=(0,1,1))
        for name,corrupt in (('late_stall',stalled),('spatial_flatten',flat),('softened',softened)):
            for amount in (.25,.5,.75):
                sigma=torch.tensor(amount);noisy=(1-sigma)*real+sigma*noise
                prediction=((noisy-corrupt)/sigma).detach().requires_grad_(True)
                generation,_=generation_loss(prediction,noise,real,valid,'t2v',**cfg['loss']['generation'])
                process,_=process_loss(noisy-sigma*prediction,real,valid,
                    cell=cfg['loss']['state_cell'],energy_floor=cfg['loss']['state_energy_floor'])
                gen_grad=torch.autograd.grad(generation,prediction,retain_graph=True)[0]
                raw_grad=torch.autograd.grad(process,prediction)[0]
                weighted=cfg['loss']['process_weight']*4*sigma*(1-sigma)*raw_grad
                target=noise-real
                direction=(weighted*(prediction.detach()-target)).sum()
                ratio=weighted.norm()/gen_grad.norm().clamp_min(1e-12)
                assert torch.isfinite(weighted).all() and direction>=-1e-8
                rows.append(dict(id=sample['id'],corruption=name,sigma=amount,
                    process=float(process.detach()),weighted_gradient_ratio=float(ratio),
                    repair_direction=float(direction)))
    ratios=torch.tensor([r['weighted_gradient_ratio'] for r in rows])
    report=dict(scope='synthetic corruptions of four real cached latents; output gradients only',
        quality_improvement_proven=False,full_model_gradient_balance_pending=True,
        weighted_gradient_ratio=dict(min=float(ratios.min()),median=float(ratios.median()),max=float(ratios.max())),
        finite_gradients=True,repair_direction_nonnegative=True,cases=rows)
    (ROOT/'reports/real_objective_checks.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='cases'}))


if __name__=='__main__':main()
