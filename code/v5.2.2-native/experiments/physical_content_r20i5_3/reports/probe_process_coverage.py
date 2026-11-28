"""Compare process-loss proposals on existing real latents; no training changes."""
import json
from pathlib import Path
import statistics
import sys

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
EXPS = ROOT.parent
SNAPSHOT = EXPS/'physical_content_r20i5/snapshots/visual_repair_v23_20261120T100002Z'
sys.path.insert(0, str(SNAPSHOT))
import bootstrap  # noqa: E402,F401
from physical_content.process_supervision import packed_states, observed_state_loss
from physgen_native.data import valid_grid


def losses(predicted, target, valid):
    true, support = packed_states(target.detach()[:, :, 1:], valid, 4)
    estimate, _ = packed_states(predicted[:, :, 1:], valid, 4)
    center = true.mean(1, keepdim=True)
    keys, query = true-center, estimate-center
    scale = (keys.square().mean((-1,-2),keepdim=True)
             + .02*true.square().mean((-1,-2),keepdim=True)).clamp_min(1e-6)
    # Column normalization MUST keep query energy. It cancels only in rows.
    distance = (query.square().mean(-1)[:,:,None]+keys.square().mean(-1)[:,None,:]
                -2*(query@keys.transpose(-1,-2))/keys.shape[-1])/scale
    reference = (keys.square().mean(-1)[:,:,None]+keys.square().mean(-1)[:,None,:]
                 -2*(keys@keys.transpose(-1,-2))/keys.shape[-1])/scale
    row, column = [], []
    for logits, target_logits in ((-distance,-reference),
                                  (-distance.transpose(-1,-2),-reference.transpose(-1,-2))):
        lp, lt = logits.log_softmax(-1), target_logits.log_softmax(-1)
        loss = ((lt.exp()*(lt-lp)).sum(-1).mean(-1)*support).sum()/support.sum()
        (row if not row else column).append(loss)
    original = observed_state_loss(predicted,target,valid,cell=4)[0]
    torch.testing.assert_close(row[0], original, atol=2e-6, rtol=2e-5)
    return dict(row=row[0], symmetric=(row[0]+column[0])*.5)


def main():
    torch.set_num_threads(4)
    torch.manual_seed(1515)
    saved = torch.load(EXPS/'physical_content_r20i5/runs/r20it5_visual_repair400/step0400.pt',
                       map_location='cpu',mmap=True,weights_only=False)
    cache = Path(saved['config']['paths']['cache'])
    prior = json.loads((EXPS/'physical_content_r20i5/reports/current_loss_probe.json').read_text())
    ids = list(prior['synthetic_output_gradient'])
    rows = {r['id']:r for r in json.loads((cache/'base/manifest.json').read_text())['records']}
    report = dict(scope='8 existing train latents; artificial failures only, not generation-quality evidence', cases={})
    for name in ids:
        target = torch.load(cache/f'base/vae/{name}.pt',map_location='cpu',weights_only=True)['latent'].float()
        valid = valid_grid(rows[name],target.shape[-2],target.shape[-1])
        stalled = target.clone(); middle=target.shape[2]//2
        stalled[:,:,middle:] = target[:,:,middle:middle+1]
        reversed_video = torch.cat((target[:,:,:1],target[:,:,1:].flip(2)),2)
        shift = torch.randn_like(target[:,:,:1]).expand_as(target)*.2
        variants = dict(clean=target, stalled=stalled, reversed=reversed_video,
                        persistent_appearance_error=target+shift,
                        real_static=target[:,:,:1].expand_as(target).clone())
        result={}
        for key, video in variants.items():
            true = video if key=='real_static' else target
            pred=video.detach().clone().requires_grad_(True)
            metrics={}
            for loss_name,value in losses(pred,true,valid).items():
                grad=torch.autograd.grad(value,pred,retain_graph=True)[0]
                error=(pred-true).detach()*valid[None,None,None]
                metrics[loss_name]=dict(loss=float(value.detach()),
                    descent_cosine=float(F.cosine_similarity(grad.flatten(),error.flatten(),dim=0)),
                    gradient_norm=float(grad.norm()))
            result[key]=metrics
        report['cases'][name]=result
    report['medians']={key:{loss:{metric:statistics.median(r[key][loss][metric] for r in report['cases'].values())
                             for metric in ('loss','descent_cosine','gradient_norm')}
                          for loss in ('row','symmetric')} for key in variants}
    (ROOT/'reports/process_coverage_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report['medians']))


if __name__=='__main__':
    main()
