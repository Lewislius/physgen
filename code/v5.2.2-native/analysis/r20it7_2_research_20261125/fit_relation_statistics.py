"""Fixed scale for the new modality from original TRAIN latents only.

Samples tensor locations, not tracked objects. Does not encode new Qwen data,
open benchmark outputs, alter cached latents, or start any model training.
"""
import argparse
import json
import math
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT)]
from observable_relations import default_offsets, _slices
from physgen_native.data import valid_grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Do not replace a previously fitted scale')
    cfg = json.loads(args.config.read_text())
    ids = json.loads(Path(cfg['train']['sample_sequence']).read_text())['ids']
    if len(ids) != 1600 or len(set(ids)) != 1600:
        raise ValueError('Only the original unique1600 training subset')
    root = Path(cfg['paths']['cache'])
    manifest = json.loads((root/'base/manifest.json').read_text())['records']
    rows = {r['id']: r for r in manifest if r['split']=='train'}
    offsets = default_offsets()
    count, total, square = (torch.zeros(len(offsets), dtype=torch.float64) for _ in range(3))
    generator = torch.Generator().manual_seed(7257201)
    torch.set_num_threads(4)
    for index, name in enumerate(ids):
        row = rows[name]
        z = torch.load(root/'base/vae'/f'{name}.pt', map_location='cpu', weights_only=True, mmap=True)['latent'].float()
        if z.shape[:2] != (1,48) or not bool(torch.isfinite(z).all()):
            raise ValueError(f'Invalid original Wan2.2 training latent: {name}')
        _, c, t, h, w = z.shape
        support = valid_grid(row, h, w)
        for k, delta in enumerate(offsets):
            pair = _slices((t,h,w), delta, False)
            if pair is None:
                continue
            a, _ = pair
            coords = [torch.randint(s.start, s.stop, (64,), generator=generator) for s in a]
            other = [x+d for x,d in zip(coords,delta)]
            left, right = z[0,:,coords[0],coords[1],coords[2]], z[0,:,other[0],other[1],other[2]]
            value = ((left*right).sum(0)/math.sqrt(c)).double()
            weight = (support[coords[1],coords[2]]*support[other[1],other[2]]).double()
            count[k] += weight.sum()
            total[k] += (weight*value).sum()
            square[k] += (weight*value.square()).sum()
        if (index+1) % 200 == 0:
            print(f'Training-only relation scale: {index+1}/1600', flush=True)
    if not bool((count > 0).all()):
        raise ValueError('A declared relation has no observed training support')
    mean = total/count
    variance = square/count-mean.square()
    if not bool((variance > 0).all()):
        raise ValueError('A declared relation is constant; revise the representation')
    record = dict(mean=mean.float(), scale=(variance+1e-6).sqrt().float(),
        offsets=offsets, sample_sequence=cfg['train']['sample_sequence'], training_examples=len(ids),
        locations_per_offset_per_video=64, source='existing original1600 VAE latents; training split only',
        include_first_native_time=True, weighted_observations=count)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(record, args.output)
    summary = dict(output=str(args.output), training_examples=len(ids), channels=len(offsets),
        mean_range=[float(mean.min()),float(mean.max())],
        scale_range=[float(record['scale'].min()),float(record['scale'].max())],
        minimum_effective_observations=float(count.min()), benchmark_data_used=False,
        qwen_encoding_performed=False, training_started=False)
    args.output.with_suffix('.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False))


if __name__=='__main__':
    main()
