"""Single existing-video objective check, not a new quality evaluation."""
import json
from pathlib import Path
import sys
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import bootstrap
from physical_content.data import TrainingData
from physical_content.process_supervision import process_loss


def main():
    torch.set_num_threads(4)
    cfg=json.loads((ROOT/'configs/r20it6_2.json').read_text())
    sample=TrainingData(cfg).get(0,device='cpu')
    real=sample['latent'];valid=sample['valid'];middle=real.shape[2]//2
    variants=dict(exact=real,reverse=real.flip(2),stall=torch.cat((real[:,:,:middle],
        real[:,:,middle-1:middle].expand(-1,-1,real.shape[2]-middle,-1,-1)),2))
    report=dict(sample=sample['id'],scores={},scope='one cached real latent; loss sensitivity, not generated-video benefit')
    for name,value in variants.items():
        pred=value.clone().requires_grad_(True)
        loss,parts=process_loss(pred,real,valid)
        gradient=torch.autograd.grad(loss,pred)[0]
        report['scores'][name]=dict(total=float(loss.detach()),**{k:float(v.detach()) for k,v in parts.items()},
            gradient_norm=float(gradient.norm()),gradient_dot_error=float((gradient*(pred.detach()-real)).sum()))
        del pred,loss,parts,gradient
    assert abs(report['scores']['exact']['total'])<1e-6
    for name in ('reverse','stall'):
        assert report['scores'][name]['total']>1e-6
        assert report['scores'][name]['gradient_dot_error']>0
    report['status']='passed'
    (ROOT/'reports/real_process_check.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__=='__main__':main()
