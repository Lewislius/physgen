"""Candidate inference on existing fixed40/60 and fixed paired16 inputs.

This does not submit a GPU job or change existing runs. A complete checkpoint
from this candidate is required; old IT7 weights cannot be substituted.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT)]
from analysis.r20it7_2_native_process_20261125.train import build_model, validate, load_null_text
from analysis.r20it7_2_native_process_20261125.session import restore_model
from analysis.r20it7_2_native_process_20261125.sampling import sample
from experiments.physical_content_r20i7.sampling import swap_reasoning
from experiments.physical_content_r20i7.evaluation_inputs import protocol, make_plan, load_case, read, PAIRED
from experiments.physical_content_r20i7.infer import write_video, save_json
from experiments.physical_content_r20i7.runtime import gpu_guard


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--suite', choices=('videophy40', 'videophy60'), required=True)
    parser.add_argument('--mode', choices=('normal','off','reasoning_swapped','source_mean_values'), default='normal')
    parser.add_argument('--paired16', action='store_true')
    parser.add_argument('--describe', action='store_true')
    args = parser.parse_args()
    if args.mode!='normal' and not args.paired16:
        raise ValueError('Controls use the existing fixed paired16 subset')
    reference, cases = protocol(args.suite, PAIRED if args.paired16 else None)
    if args.describe:
        print(json.dumps(dict(suite=args.suite, cases=[c['id'] for c in cases], mode=args.mode,
            checkpoint=str(args.checkpoint), fps=24, generated=False)))
        return
    gpu_guard()
    torch.set_num_threads(4)
    record = torch.load(args.checkpoint, map_location='cpu', weights_only=False, mmap=True)
    cfg = record['config']
    validate(cfg)
    if record['update']!=cfg['train']['max_updates']:
        raise ValueError('Formal comparison uses the completed candidate checkpoint')
    plan = make_plan(cfg, reference, cases, args.checkpoint, args.suite, args.mode)
    plan['model']['source'] = str(HERE)
    if args.mode=='source_mean_values':
        plan['control_definition'] = ('Per-sample word means replace BOTH full Qwen and native reasoning '
            'word sequences before the private content bridges; target caption and clock are retained.')
    elif args.mode=='off':
        plan['control_definition'] = ('Reasoning context is omitted. Trained native LoRA and the identical '
            'video clock remain active; this is not the official untrained Wan baseline.')
    plan['conditioning'] = 'Complete reasoning context in native text attention; no separate physical appearance executor'
    manifest = args.output/'manifest.json'
    if manifest.exists() and read(manifest)!=plan:
        raise ValueError('Output directory belongs to a different model or protocol')
    null_text = load_null_text(cfg, device='cuda')
    model = build_model(cfg)
    restore_model(model, record)
    del record
    model.eval().requires_grad_(False)
    from physgen_native.decoder import VideoDecoder
    decoder = VideoDecoder(cfg).eval()
    save_json(manifest, plan)
    for index, case in enumerate(cases):
        path = args.output/'cases'/case['id']/'planned.mp4'
        metadata = path.with_suffix('.json')
        donor = cases[(index+1)%len(cases)] if args.mode=='reasoning_swapped' else None
        identity = dict(checkpoint=str(args.checkpoint.resolve()), revision=cfg['version'],
            case=case['id'], caption=case['caption'], mode=args.mode, sampling=plan['sampling'],
            fps=24, donor=donor['id'] if donor else None)
        if path.exists() and metadata.exists():
            prior = read(metadata)
            if any(prior.get(k)!=v for k,v in identity.items()):
                raise ValueError('Existing video belongs to another comparison')
            continue
        if any(path.with_suffix('.'+task+'.json').exists() for task in ('sa','pc')):
            raise ValueError('A scored video cannot be silently regenerated')
        start = time.monotonic()
        inputs = load_case(case, cfg)
        if not torch.equal(inputs['null_text'], null_text):
            raise ValueError('Evaluation empty-text cache differs from the one trained')
        if donor:
            other = load_case(donor, cfg)
            inputs['evidence'] = swap_reasoning(inputs['evidence'], other['evidence'])
            del other
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            latent = sample(model, inputs['noise'], inputs['evidence'], inputs['null_evidence'],
                inputs['text'], inputs['null_text'], plan['sampling'], video_times=inputs['video_times'],
                mode='normal' if donor else ('reasoning_off' if args.mode=='off' else args.mode))
            frames = decoder(latent)
        if tuple(frames.shape)!=(81,3,480,832):
            raise ValueError('Decoded geometry differs from the fixed protocol')
        rgb = ((frames.permute(0,2,3,1).clamp(-1,1)+1)*127.5).round().byte().cpu().numpy()
        path.parent.mkdir(parents=True, exist_ok=True)
        write_video(rgb, path, 24)
        save_json(metadata, dict(identity, seed=inputs['seed'], seconds=time.monotonic()-start))
        print(f'{args.mode}: {index+1}/{len(cases)} {case["id"]}', flush=True)
        del inputs, latent, frames, rgb
    save_json(args.output/'generation_status.json', dict(status='completed', cases=len(cases),
        suite=args.suite, checkpoint=str(args.checkpoint.resolve()), mode=args.mode))


if __name__=='__main__':
    main()
