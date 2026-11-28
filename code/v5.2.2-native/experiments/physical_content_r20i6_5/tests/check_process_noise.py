"""Real-cache check of process gradients across sigma; no video-quality claim."""
import json
from pathlib import Path
import sys
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import bootstrap
from physical_content.data import TrainingData
from physical_content.process_supervision import process_loss
from physical_content.objectives import process_noise_weight
from physical_content.supervision import generation_loss


def main():
    torch.set_num_threads(4);torch.manual_seed(6505)
    cfg=json.loads((ROOT/'candidate.json').read_text());loss_cfg=cfg['loss']
    sample=TrainingData(cfg).get(0,device='cpu')
    real,valid=sample['latent'],sample['valid']
    noise=torch.randn_like(real);error=.1*torch.randn_like(real)
    records=[];previous=None
    for value in (.001,.01,.05,.1,.5,.9):
        sigma=torch.tensor(value)
        prediction=(noise-real+error).detach().requires_grad_()
        noisy=(1-sigma)*real+sigma*noise
        raw,_=process_loss(noisy-sigma*prediction,real,valid,
            spatial_cell=loss_cfg['spatial_cell'],temporal_cell=loss_cfg['temporal_cell'],
            temporal_gaps=loss_cfg['temporal_gaps'],query_chunk=loss_cfg['state_query_chunk'],
            energy_floor=loss_cfg['state_energy_floor'],spatial_weight=loss_cfg['spatial_weight'],
            temporal_weight=loss_cfg['temporal_weight'],relation_weight=0.)
        raw_grad=torch.autograd.grad(raw,prediction)[0]
        generation,_=generation_loss(prediction,noise,real,valid,'t2v',**loss_cfg['generation'])
        gen_grad=torch.autograd.grad(generation,prediction)[0]
        old_factor=loss_cfg['process_weight']*4*sigma*(1-sigma)
        new_factor=loss_cfg['process_weight']*process_noise_weight(sigma,loss_cfg)
        gradient=new_factor*raw_grad
        assert raw>=-1e-12 and torch.isfinite(gradient).all() and gradient.norm()>0
        row=dict(sigma=value,raw_process=float(raw.detach()),
            previous_process_gradient_norm=float((old_factor*raw_grad).norm()),
            corrected_process_gradient_norm=float(gradient.norm()),
            corrected_to_generation_gradient_ratio=float(gradient.norm()/gen_grad.norm()))
        if value==.001:previous=gradient
        if value==.01:
            ratio=float(gradient.norm()/previous.norm())
            cosine=float(torch.nn.functional.cosine_similarity(gradient.flatten().double(),previous.flatten().double(),dim=0))
            assert .7<ratio<1.3 and cosine>.99,(ratio,cosine)
            row.update(low_sigma_gradient_ratio=ratio,low_sigma_gradient_cosine=cosine)
        records.append(row)
        del prediction,raw,raw_grad,gen_grad,gradient
    zero,_=process_loss(real,real,valid,relation_weight=0.)
    torch.testing.assert_close(zero,torch.zeros_like(zero),atol=1e-10,rtol=0)
    result=dict(status='passed',sample=sample['id'],shape=list(real.shape),records=records,
        exact_target_loss=float(zero),training_submitted=False,
        evidence_scope='One full real cached video; controlled equal velocity error verifies sigma scaling, not physics or image quality.')
    (ROOT/'reports/process_noise_check.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
