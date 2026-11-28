"""Same-protocol IT7 fixed40/60 inference using the new completed model only."""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from analysis.r20it7_parallel_ffn_20261125.factory import build_model, PrefixTokenizer, restore_model
from analysis.r20it7_parallel_ffn_20261125.sampling import sample, swap_reasoning
from experiments.physical_content_r20i7.evaluation_inputs import protocol, load_case, make_plan, read
from experiments.physical_content_r20i7.infer import save_json, write_video
from experiments.physical_content_r20i7.runtime import gpu_guard

MODES = ('normal','off','reasoning_swapped','source_mean_values','metaquery_off')


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--suite', choices=('videophy40','videophy60'), required=True)
    parser.add_argument('--cases', nargs='+')
    parser.add_argument('--mode', choices=MODES, default='normal')
    parser.add_argument('--describe', action='store_true')
    args = parser.parse_args()
    reference, cases = protocol(args.suite, args.cases)
    if args.describe:
        print(json.dumps(dict(suite=args.suite, count=len(cases), mode=args.mode,
                              fps=24, generated=False)))
        return
    if args.mode == 'reasoning_swapped' and len(cases) < 2:
        raise ValueError('A distinct donor is required')
    gpu_guard()
    torch.set_num_threads(4)
    record = torch.load(args.checkpoint, map_location='cpu', weights_only=False, mmap=True)
    cfg = record['config']
    if record['update'] != cfg['train']['max_updates']:
        raise ValueError('Use the declared completed checkpoint')
    plan = make_plan(cfg, reference, cases, args.checkpoint, args.suite, args.mode)
    plan.update(source=str(HERE), online_frozen_Qwen_queries=True,
        native_caption_attention_frozen=True,
        swap_scope=('whole donor cached source plus donor MetaQuery encoding context; target native caption retained'
                    if args.mode == 'reasoning_swapped' else None))
    plan['model'].update(source=str(HERE), frozen_query_encoder=cfg['paths']['qwen_checkpoint'],
                         source_layers=list(cfg['model']['injection_layers']))
    manifest = args.output/'manifest.json'
    if manifest.exists() and read(manifest) != plan:
        raise ValueError('Existing output uses a different experiment or protocol')
    model = build_model(cfg)
    restore_model(model, cfg, record)
    del record
    model.eval().requires_grad_(False)
    prefixes = PrefixTokenizer(cfg['paths']['qwen_checkpoint'])
    from physgen_native.decoder import VideoDecoder
    decoder = VideoDecoder(cfg).eval()
    save_json(manifest, plan)
    for index, case in enumerate(cases):
        path = args.output/'cases'/case['id']/'planned.mp4'
        metadata = path.with_suffix('.json')
        donor = cases[(index+1)%len(cases)] if args.mode == 'reasoning_swapped' else None
        identity = dict(checkpoint=str(args.checkpoint.resolve()), revision=cfg['version'],
            case=case['id'], caption=case['caption'], mode=args.mode, sampling=plan['sampling'],
            fps=24, donor=donor['id'] if donor else None)
        if path.is_file() and metadata.is_file():
            previous = read(metadata)
            if any(previous.get(k) != v for k,v in identity.items()):
                raise ValueError('Existing video has a different identity')
            continue
        if any(path.with_suffix(f'.{kind}.json').exists() for kind in ('sa','pc')):
            raise ValueError('Do not regenerate beneath cached scores')
        began = time.monotonic()
        inputs = load_case(case, cfg)
        if donor is not None:
            other = load_case(donor, cfg)
            inputs['evidence'] = swap_reasoning(inputs['evidence'], other['evidence'])
            del other
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            latent = sample(model, inputs['noise'], inputs['evidence'], inputs['null_evidence'],
                inputs['text'], inputs['null_text'], plan['sampling'], video_times=inputs['video_times'],
                prefixes=prefixes, mode='normal' if donor is not None else args.mode)
            frames = decoder(latent)
        if tuple(frames.shape) != (81,3,480,832):
            raise ValueError('The decoded video differs from the fixed40/60 protocol')
        rgb = ((frames.permute(0,2,3,1).clamp(-1,1)+1)*127.5).round().byte().cpu().numpy()
        path.parent.mkdir(parents=True, exist_ok=True)
        write_video(rgb, path, 24)
        save_json(metadata, dict(identity, seconds=time.monotonic()-began, seed=inputs['seed']))
        print(f'{args.mode}: {index+1}/{len(cases)} {case["id"]}', flush=True)
        del inputs, latent, frames, rgb
    save_json(args.output/'generation_status.json', dict(status='completed', suite=args.suite,
        cases=len(cases), mode=args.mode, checkpoint=str(args.checkpoint.resolve())))


if __name__ == '__main__':
    main()
