"""Original-caption inference from a verified actual IT10 milestone."""
import argparse
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import torch
from experiments.physical_content_r20i10.physical_content.factory import build_runtime, validate_config
from experiments.physical_content_r20i10.physical_content.model import JointPhysicalWan
from experiments.physical_content_r20i10.evaluation_inputs import protocol, load_case, make_plan
from experiments.physical_content_r20i10.sampling import sample
from experiments.physical_content_r20i9_2.physical_content.conditions import swap_reasoning
from experiments.physical_content_r20i7.infer import save_json, write_video


def checkpoint_config(record, *, final_only=True):
    cfg = record['model']['model_recipe']['runtime_configuration']
    validate_config(cfg)
    allowed = (400,) if final_only else (100, 200, 300, 400)
    if (record['train'] != cfg['train'] or record['loss'] != cfg['loss']
            or record['update'] not in allowed or record['cursor'] != record['update'] * 4):
        raise ValueError('Checkpoint must be an actual declared training milestone')
    return cfg


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--suite', choices=('videophy40', 'videophy60'), required=True)
    parser.add_argument('--mode', choices=JointPhysicalWan.modes, default='normal')
    parser.add_argument('--cases', nargs='+')
    args = parser.parse_args()
    torch.set_num_threads(4)
    reference, cases = protocol(args.suite, args.cases)
    if args.mode == 'reasoning_swapped' and len(cases) < 2:
        raise ValueError('Use distinct complete reasoning donors')
    record = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    cfg = checkpoint_config(record, final_only=False)
    plan = make_plan(cfg, reference, cases, args.checkpoint, args.suite, args.mode,
                     checkpoint_step=record['update'])
    manifest = args.output/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text()) != plan:
        raise ValueError('Do not overwrite a different evaluation protocol')
    model, tokenizer = build_runtime(cfg)
    model.load_learned_checkpoint(record['model'])
    del record
    model.eval().requires_grad_(False)
    from physgen_native.decoder import VideoDecoder
    decoder = VideoDecoder(cfg).eval()
    save_json(manifest, plan)
    for index, case in enumerate(cases):
        path = args.output/'cases'/case['id']/'planned.mp4'
        metadata = path.with_suffix('.json')
        donor = cases[(index + 1) % len(cases)] if args.mode == 'reasoning_swapped' else None
        identity = dict(checkpoint=plan['checkpoint'], checkpoint_step=plan['checkpoint_step'],
            revision=plan['revision'], case=case['id'], caption=case['caption'],
            generation_caption=case['caption'], mode=args.mode, sampling=plan['sampling'],
            fps=24, prompt_variant='original', donor=donor['id'] if donor else None)
        if path.is_file() and metadata.is_file():
            previous = json.loads(metadata.read_text())
            if any(previous.get(k) != v for k, v in identity.items()):
                raise ValueError('Saved video belongs to another checkpoint/condition')
            continue
        if any(path.with_suffix(f'.{kind}.json').exists() for kind in ('sa', 'pc')):
            raise ValueError('Preserve videos associated with completed official scores')
        began = time.monotonic()
        inputs = load_case(case, cfg)
        if donor:
            other = load_case(donor, cfg)
            inputs['evidence'] = swap_reasoning(inputs['evidence'], other['evidence'])
            del other
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            latent = sample(model, inputs['noise'], inputs['evidence'], inputs['null_evidence'],
                inputs['text'], inputs['null_text'], plan['sampling'], video_times=inputs['video_times'],
                target_request=case['caption'], tokenizer=tokenizer, mode=args.mode)
            frames = decoder(latent)
        if tuple(frames.shape) != (81, 3, 480, 832) or not bool(torch.isfinite(frames).all()):
            raise ValueError('Unexpected full-video decode')
        rgb = ((frames.permute(0, 2, 3, 1).clamp(-1, 1) + 1) * 127.5).round().byte().cpu().numpy()
        path.parent.mkdir(parents=True, exist_ok=True)
        write_video(rgb, path, 24)
        save_json(metadata, dict(identity, seconds=time.monotonic()-began, seed=inputs['seed']))
        print(f'{args.mode}: {index+1}/{len(cases)} {case["id"]}', flush=True)
        del inputs, latent, frames, rgb
    save_json(args.output/'generation_status.json', dict(status='completed', suite=args.suite,
        count=len(cases), mode=args.mode, checkpoint=str(args.checkpoint.resolve())))


if __name__ == '__main__':
    main()
