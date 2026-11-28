"""Production original-caption generation, also usable from a live saved model."""
import argparse
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import torch

from experiments.physical_content_r20i12.physical_content.factory import build_runtime, validate_config
from experiments.physical_content_r20i12.physical_content.model import SceneGroundedPhysicalWan
from experiments.physical_content_r20i12.evaluation_inputs import protocol, load_case, make_plan
from experiments.physical_content_r20i12.quality_preview import generate_rgb
from experiments.physical_content_r20i11.infer import case_identity, completed_video
from experiments.physical_content_r20i9_2.physical_content.conditions import swap_reasoning
from experiments.physical_content_r20i7.infer import save_json, write_video


def checkpoint_config(record, *, final_only=True):
    cfg = record['model']['model_recipe']['runtime_configuration']
    validate_config(cfg)
    allowed = (400,) if final_only else (100, 200, 300, 400)
    if (record['train'] != cfg['train'] or record['loss'] != cfg['loss']
            or record['update'] not in allowed or record['cursor'] != record['update'] * 4):
        raise ValueError('Use an actual declared training milestone')
    return cfg


@torch.no_grad()
def generate_checkpoint(checkpoint, output, suite, mode='normal', cases=None, *,
                        model=None, tokenizer=None, decoder=None, final_only=True):
    """Reuse a live model only immediately after saving this same final checkpoint.

    The CLI restores the exact saved parameters. The training caller supplies
    those same in-memory parameters after its atomic final save. Both paths use
    generate_rgb, including exactly the same sampler and RGB conversion.
    """
    checkpoint, output = Path(checkpoint), Path(output)
    if mode not in SceneGroundedPhysicalWan.modes:
        raise ValueError('Use a declared physical intervention')
    reference, rows = protocol(suite, cases)
    if mode == 'reasoning_swapped' and len(rows) < 2:
        raise ValueError('Use distinct complete reasoning donors')
    record = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    cfg = checkpoint_config(record, final_only=final_only)
    plan = make_plan(cfg, reference, rows, checkpoint, suite, mode,
                     checkpoint_step=record['update'])
    manifest = output/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text()) != plan:
        raise ValueError('Preserve an existing evaluation with different inputs')
    pending = []
    for index, case in enumerate(rows):
        donor = rows[(index + 1) % len(rows)] if mode == 'reasoning_swapped' else None
        path = output/'cases'/case['id']/'planned.mp4'
        if not completed_video(path, case_identity(plan, case, donor)):
            pending.append(case['id'])
    if not pending:
        del record
        save_json(manifest, plan)
        save_json(output/'generation_status.json', dict(status='completed', suite=suite,
            count=len(rows), mode=mode, checkpoint=str(checkpoint.resolve()),
            reused_complete_generation=True, model_loaded=False))
        return model, tokenizer, decoder
    if (model is None) != (tokenizer is None):
        raise ValueError('A live model and its tokenizer must be supplied together')
    if model is None:
        model, tokenizer = build_runtime(cfg)
        model.load_learned_checkpoint(record['model'])
    elif model.cfg != cfg or model.schema != cfg['version']:
        raise ValueError('The live model belongs to a different saved recipe')
    del record
    model.eval().requires_grad_(False)
    if decoder is None:
        from physgen_native.decoder import VideoDecoder
        decoder = VideoDecoder(cfg).eval()
    save_json(manifest, plan)
    for index, case in enumerate(rows):
        path = output/'cases'/case['id']/'planned.mp4'
        donor = rows[(index + 1) % len(rows)] if mode == 'reasoning_swapped' else None
        identity = case_identity(plan, case, donor)
        if completed_video(path, identity):
            continue
        if any(path.with_suffix(f'.{kind}.json').exists() for kind in ('sa', 'pc')):
            raise ValueError('Preserve videos associated with existing official scores')
        began = time.monotonic()
        inputs = load_case(case, cfg)
        if donor is not None:
            other = load_case(donor, cfg)
            inputs['evidence'] = swap_reasoning(inputs['evidence'], other['evidence'])
            del other
        rgb = generate_rgb(model, tokenizer, decoder, inputs, plan['sampling'],
                           case['caption'], mode=mode)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_video(rgb, path, 24)
        save_json(path.with_suffix('.json'), dict(identity,
            seconds=time.monotonic()-began, seed=inputs['seed']))
        print(f'{mode}: {index+1}/{len(rows)} {case["id"]}', flush=True)
        del inputs, rgb
    save_json(output/'generation_status.json', dict(status='completed', suite=suite,
        count=len(rows), mode=mode, checkpoint=str(checkpoint.resolve())))
    return model, tokenizer, decoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--suite', choices=('videophy40', 'videophy60'), required=True)
    parser.add_argument('--mode', choices=SceneGroundedPhysicalWan.modes, default='normal')
    parser.add_argument('--cases', nargs='+')
    args = parser.parse_args()
    torch.set_num_threads(4)
    generate_checkpoint(args.checkpoint, args.output, args.suite, args.mode,
                        args.cases, final_only=False)


if __name__ == '__main__':
    main()
