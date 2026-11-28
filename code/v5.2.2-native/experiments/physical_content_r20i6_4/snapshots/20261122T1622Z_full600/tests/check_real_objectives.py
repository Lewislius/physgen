"""Check real-cache objective directions on detail loss, attenuation and stalling."""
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
from runtime import source_contract


def main():
    torch.set_num_threads(2)
    cfg=json.loads((ROOT/'configs/r20it6_4.json').read_text())
    data=TrainingData(cfg)
    spec=cfg['loss']
    opts=dict(spatial_cell=spec['spatial_cell'],temporal_cell=spec['temporal_cell'],
        temporal_gaps=spec['temporal_gaps'],relation_cells=spec['relation_cells'],
        query_chunk=spec['state_query_chunk'],energy_floor=spec['state_energy_floor'],
        kl_weight=spec['kl_weight'],relation_weight=spec['relation_weight'])
    rows=[]
    for index in (0,800):
        sample=data.get(index,device='cpu');real=sample['latent'];valid=sample['valid']
        smooth=F.interpolate(F.avg_pool3d(real,(1,3,4)),size=real.shape[2:],mode='nearest')
        stalled=real.clone();stalled[:,:,11:]=real[:,:,10:11]
        reversed_time=real.clone();reversed_time[:,:,1:]=real[:,:,1:].flip(2)
        corruptions=dict(spatial_detail_removed=smooth,signal_attenuated=.3*real,
                         latter_half_stalled=stalled,time_reversed=reversed_time)
        exact,_=process_loss(real,real,valid,**opts)
        assert abs(float(exact))<1e-6
        for name,value in corruptions.items():
            estimate=value.detach().requires_grad_(True)
            # sigma=.5 and fixed zero noise only translate the same actual
            # clean prediction to the production FM output parameterization.
            sigma=.5;noise=torch.zeros_like(real)
            velocity=((1-sigma)*real+sigma*noise-estimate)/sigma
            generation,_=generation_loss(velocity,noise,real,valid,'t2v',**spec['generation'])
            process,_=process_loss(estimate,real,valid,**opts)
            gg,=torch.autograd.grad(generation,estimate,retain_graph=True)
            gp,=torch.autograd.grad(process,estimate)
            error=(estimate.detach()-real)*valid[None,None,None]
            projection=float((gp*error).sum())
            assert torch.isfinite(gp).all() and projection>0,(sample['id'],name,projection)
            step=.01*error.norm()/gp.norm().clamp_min(1e-12)
            with torch.no_grad():
                after,_=process_loss(estimate-step*gp,real,valid,**opts)
            assert after<process.detach(),(sample['id'],name,float(process),float(after))
            weighted=spec['process_weight']*4*sigma*(1-sigma)*gp
            rows.append(dict(sample=sample['id'],corruption=name,process=float(process.detach()),
                process_after_step=float(after),corrective_projection=projection,
                weighted_process_to_generation_gradient=float(weighted.norm()/gg.norm()),
                gradient_cosine_with_generation=float(F.cosine_similarity(gp.flatten(),gg.flatten(),dim=0))))
    result=dict(status='passed',source_contract=source_contract(cfg),rows=rows,
        scope='real latent supervision direction only; no anatomical/physical generation quality claim',
        GPU_used=False,quality_improvement_proven=False)
    (ROOT/'reports/real_objective_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(status='passed',rows=rows),ensure_ascii=False))


if __name__=='__main__':main()
