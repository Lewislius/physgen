"""Generate the ProPhy/VideoPhy2 600 cases with the R20IT2 step0400 checkpoint.

Request-only T2V; the prepared positive/negative evidence, T5 context, times
and 42+index noise are read from cache. Sampling uses the R20IT2 checkpoint's
own inference policy (50 shifted-Euler steps, shift5, CFG5, 81 frames,
832x480); the mp4 is written at the ProPhy protocol's 16 fps.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import imageio.v2 as imageio
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from common import CACHE, I2, gpu_guard, plan, read, save

sys.path.insert(0, str(I2))
import bootstrap  # noqa: F401
from physical_content.model import PhysicalModel


def write_video(frames, path, fps):
    path = Path(path)
    temporary = path.with_suffix('.partial.mp4')
    try:
        with imageio.get_writer(
                str(temporary), fps=fps, codec='libx264', pixelformat='yuv420p',
                macro_block_size=None,
                ffmpeg_params=['-crf', '18', '-pix_fmt', 'yuv420p']) as stream:
            for frame in frames:
                stream.append_data(frame)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_model(spec):
    saved = torch.load(spec['checkpoint'], map_location='cpu', weights_only=False, mmap=True)
    if (saved['variant_id'], saved['update'], saved['task']) != ('R20IT2', 400, 't2v'):
        raise ValueError('Expected the completed R20IT2 T2V step0400 checkpoint')
    if 'design_hash' in spec and saved['design_hash'] != spec['design_hash']:
        raise ValueError('Checkpoint design changed')
    cfg = saved['config']
    model = PhysicalModel(cfg)
    if saved.get('physical_source_layers') != list(model.injection_layers):
        raise ValueError('Inference physical source/injection layers differ from training')
    parameters = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    if set(saved['model']) != set(model.learned_names):
        raise ValueError('Checkpoint ownership differs from the model')
    with torch.no_grad():
        for name, value in saved['model'].items():
            parameters[name].copy_(value)
        for name, value in saved['constants'].items():
            buffers[name].copy_(value)
    del saved
    model.eval().requires_grad_(False)
    from physgen_native.decoder import VideoDecoder
    decoder = VideoDecoder(cfg).eval()
    return model, decoder, cfg


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, default=ROOT / 'protocol.json')
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        raise ValueError('shard must be in [0, shards)')
    protocol = plan(args.protocol)
    spec = protocol['model']
    workspace = Path(protocol.get('workspace', ROOT))
    output = workspace/'outputs'/spec['name']
    cache = Path(protocol.get('input_cache', CACHE))
    cases = [case for index, case in enumerate(protocol['cases'])
             if index % args.shards == args.shard]
    job = workspace / 'jobs' / os.getenv('DET_EXPERIMENT_ID', 'local')
    job = job / f'generate_shard{args.shard}'
    job.mkdir(parents=True, exist_ok=True)
    gpu_guard(job)
    model, decoder, cfg = load_model(spec)
    policy = cfg['inference']
    fps = float(protocol['sampling']['fps'])
    output.mkdir(parents=True, exist_ok=True)
    pending = []
    for case in cases:
        folder = output / 'cases' / case['id']
        if (folder / 'video.mp4').is_file() and (folder / 'video.json').is_file():
            continue
        pending.append(case)
    if args.limit:
        pending = pending[:args.limit]
    print(json.dumps(dict(stage='generate', shard=args.shard,
                          requested=len(cases), pending=len(pending),
                          fps=fps, steps=policy['steps'],
                          shift=policy['shift'], cfg=policy['cfg'])), flush=True)
    for index, case in enumerate(pending):
        begin = time.monotonic()
        folder = cache / case['id']
        generation_caption = case.get('generation_caption', case['caption'])
        positive = torch.load(folder / 'positive.pt', map_location='cpu',
                              weights_only=True)
        negative = torch.load(folder / 'negative.pt', map_location='cpu',
                              weights_only=True)
        if positive['caption'] != generation_caption or negative['caption']:
            raise ValueError(f'{case["id"]}: generation cache has different prompts')
        positive = {key: (value.cuda() if torch.is_tensor(value) else value)
                    for key, value in positive.items()}
        negative = {key: (value.cuda() if torch.is_tensor(value) else value)
                    for key, value in negative.items()}
        conditions = torch.load(folder / 'conditions.pt', map_location='cpu',
                                weights_only=True)
        noise = torch.load(folder / 'noise.pt', map_location='cpu',
                           weights_only=True)
        text = conditions['text'].float().cuda()
        null_text = conditions['null_text'].float().cuda()
        times = conditions['times'].float().cuda()[None]
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            content, groups = model.prepare_content(positive, text)
            null_content, null_groups = model.prepare_content(negative, null_text)
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            x = noise.cuda().clone()
            grid = torch.linspace(1, 0, policy['steps'] + 1, device='cuda')
            grid = policy['shift'] * grid / (1 + (policy['shift'] - 1) * grid)
            for step in range(policy['steps']):
                pos, _ = model.velocity(
                    x, None, text, grid[step], content, groups, times)
                neg, _ = model.velocity(
                    x, None, null_text, grid[step], null_content, null_groups, times)
                velocity = neg + policy['cfg'] * (pos - neg)
                x = x + (grid[step + 1] - grid[step]) * velocity
                if (step + 1) % 10 == 0:
                    print(json.dumps(dict(stage='sampling', case=case['id'],
                                          step=step + 1)), flush=True)
            frames = decoder(x)
        rgb = ((frames.permute(0, 2, 3, 1).clamp(-1, 1) + 1) * 127.5
               ).round().byte().cpu().numpy()
        destination = output / 'cases' / case['id']
        destination.mkdir(parents=True, exist_ok=True)
        write_video(rgb, destination / 'video.mp4', fps)
        save(destination / 'video.json', dict(
            case=case['id'], caption=case['caption'], is_hard=case['is_hard'],
            generation_caption=generation_caption,
            source_case=case['source_id'],
            seed=int(read(folder / 'ready.json')['seed']),
            model=protocol['model'], sampling=protocol['sampling'],
            task='t2v', first_frame_used=False,
            seconds=time.monotonic() - begin, scope=protocol['scope']))
        print(json.dumps(dict(stage='video_complete', case=case['id'],
                              index=index + 1, total=len(pending),
                              seconds=time.monotonic() - begin)), flush=True)
        save(job / 'status.json', dict(
            status='running', shard=args.shard, shards=args.shards,
            complete=index + 1, requested=len(pending),
            experiment_id=os.getenv('DET_EXPERIMENT_ID')))
        del positive, negative, conditions, noise, content, null_content
        del x, pos, neg, velocity, frames, rgb, text, null_text, times
        gc.collect()
        torch.cuda.empty_cache()
    save(job / 'status.json', dict(
        status='completed', shard=args.shard, shards=args.shards,
        complete=len(pending), requested=len(pending),
        experiment_id=os.getenv('DET_EXPERIMENT_ID')))


if __name__ == '__main__':
    main()
