"""Two existing training latents: interface and controlled-error check only."""
import json
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT)]
from process import process_loss, video_objective
from experiments.physical_content_r20i7.physical_content.objectives import flow_task
from physgen_native.data import valid_grid


def run():
    torch.set_num_threads(2)
    torch.manual_seed(72528)
    cfg = json.loads((ROOT/'experiments/physical_content_r20i7/runs/fresh400_1600_blk96_20261124T114241Z/config.json').read_text())
    cache = Path(cfg['paths']['cache'])
    ids = json.loads(Path(cfg['train']['sample_sequence']).read_text())['ids']
    records = {r['id']: r for r in json.loads((cache/'base/manifest.json').read_text())['records']}
    rows = []
    for index in (0, 400):
        name = ids[index]
        latent = torch.load(cache/f'base/vae/{name}.pt', map_location='cpu', weights_only=True)['latent'].float()
        h, w = latent.shape[-2:]
        y, x = h//2-5, w//2-5
        valid = valid_grid(records[name], h, w)[y:y+11, x:x+11]
        real = latent[..., y:y+11, x:x+11]
        noise, error = torch.randn_like(real), torch.randn_like(real)*.3
        row = {'sample': name, 'scope': 'all latent times, central 11x11 crop; controlled errors, not generation',
               'noise': {}}
        for sigma in (.001, .1, .5):
            task = flow_task(real, noise, sigma)
            pred = (task.target+error).requires_grad_()
            total, parts = video_objective(pred, task, real, valid, update=32)
            gp = torch.autograd.grad(parts['weighted_process'], pred, retain_graph=True)[0]
            gg = torch.autograd.grad(parts['generation'], pred)[0]
            row['noise'][str(sigma)] = {'raw_process': float(parts['raw_process'].detach()),
                'normalized_process': float(parts['process'].detach()),
                'weighted_process': float(parts['weighted_process'].detach()),
                'output_gradient_ratio': float(gp.norm()/gg.norm())}
        for key, estimate in {
            'erase': torch.zeros_like(real),
            'stall': real[:, :, :1].expand_as(real),
            'reverse': torch.cat((real[:, :, :1], real[:, :, 1:].flip(2)), 2),
        }.items():
            loss, _ = process_loss(estimate, real, valid)
            row.setdefault('failures', {})[key] = float(loss)
        keys = real[0, :, real.shape[2]//2, 2:9, 2:9].flatten(1).T
        row['real_spatial_rank_default_tolerance'] = int(torch.linalg.matrix_rank(keys-keys.mean(0)))
        rows.append(row)
    report = {'scope': 'two existing real training caches, controlled errors; no new encoding or generated videos',
              'rows': rows, 'process_weight': .2, 'normalization': 'raw KL / sigma**2',
              'weight_finalized': False}
    (HERE/'process_real_probe.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    run()
