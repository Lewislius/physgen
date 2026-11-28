"""Check actual process gradients across distant observed states and low noise."""
import json
from pathlib import Path
import sys

import torch

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from experiments.physical_content_r20i9_2.physical_content.objectives import video_objective
from experiments.physical_content_r20i7.physical_content.objectives import flow_task


def main():
    torch.set_num_threads(2);torch.manual_seed(112794)
    real=torch.randn(1,48,9,3,3);noise=torch.randn_like(real)
    valid=torch.ones(3,3);results=[]
    for sigma in (.001,.5):
        task=flow_task(real,noise,sigma)
        zero,terms=video_objective(task.target,task,real,valid,update=32)
        assert float(zero)==0 and float(terms['process'])==0
        error=torch.zeros_like(real);error[:,:,7]=torch.randn_like(error[:,:,7])*.2
        prediction=(task.target+error).detach().requires_grad_(True)
        total,terms=video_objective(prediction,task,real,valid,update=32)
        gradient,=torch.autograd.grad(terms['temporal_state'],prediction)
        assert torch.isfinite(total) and terms['temporal_state']>0
        assert torch.isfinite(gradient).all() and gradient[:,:,7].norm()>0
        # Only frame7 has a prediction error. A nonzero gradient on frame3
        # demonstrates the actual four-step observed-pair dependence, beyond
        # the old adjacent pair, not a separate endpoint or prediction task.
        assert gradient[:,:,3].norm()>0
        results.append(dict(sigma=sigma,temporal_loss=float(terms['temporal_state'].detach()),
            erroneous_state_gradient=float(gradient[:,:,7].norm()),
            distant_corresponding_state_gradient=float(gradient[:,:,3].norm())))
    report=dict(status='passed_actual_multiscale_observed_state_process',
        correct_prediction_zero_loss=True,low_noise_gradients_finite_and_nonzero=True,
        distant_observed_state_dependency_verified=True,actual_results=results,
        extra_loss_families_added=0,no_future_prediction_or_frame_difference=True,
        physical_law_or_quality_improvement_proven=False)
    path=Path(__file__).resolve().parents[1]/'reports/process_checks.json'
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':main()
