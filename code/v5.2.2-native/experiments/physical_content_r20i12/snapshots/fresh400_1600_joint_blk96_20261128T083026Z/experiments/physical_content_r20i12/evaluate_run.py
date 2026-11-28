"""Original40, reused+20/full60 and the five declared paired16 conditions."""
import argparse
from contextlib import contextmanager
import gc
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import torch

from experiments.physical_content_r20i12.evaluation_inputs import PAIRED
from experiments.physical_content_r20i12.infer import checkpoint_config, generate_checkpoint
from experiments.physical_content_r20i11.evaluate import completed_rows
from experiments.physical_content_r20i7.evaluate_run import (
    reuse_first40, scoring_environment, paired_scores)
from experiments.physical_content_r20i7.infer import save_json

CONTROLS = ('off', 'reasoning_swapped', 'source_mean_values',
            'physical_video_context_off', 'caption_grounding_off')


def stages():
    return [dict(name=suite, suite=suite, mode='normal', cases=None)
            for suite in ('videophy40', 'videophy60')] + [
        dict(name=f'controls/{mode}', suite='videophy40', mode=mode, cases=list(PAIRED))
        for mode in CONTROLS]


@contextmanager
def release_generation_gpu(model, decoder):
    """Let the official scorer own VRAM, retaining foundations in host RAM.

    No dtype conversion or model reconstruction is performed. The scorer runs
    in its established environment in a separate process, just as previously.
    """
    owners = [(module, next(module.parameters()).device)
              for module in (model, decoder) if module is not None]
    try:
        for module, device in owners:
            if device.type == 'cuda':
                module.to('cpu')
        gc.collect()
        if any(device.type == 'cuda' for _, device in owners):
            torch.cuda.empty_cache()
        yield
    finally:
        for module, device in owners:
            if device.type == 'cuda':
                module.to(device)


def evaluate(checkpoint, output, *, model=None, tokenizer=None):
    checkpoint, output = Path(checkpoint), Path(output)
    record = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    cfg = checkpoint_config(record)
    del record
    if cfg['evaluation']['controls'] != list(CONTROLS):
        raise ValueError('Evaluation conditions differ from the saved recipe')
    if model is not None and any(p.grad is not None for p in model.parameters()):
        raise ValueError('Release completed training gradients before final evaluation')
    logs = output/'logs'
    logs.mkdir(parents=True, exist_ok=True)
    score_python, score_env = scoring_environment()
    decoder = None
    for stage in stages():
        if stage['suite'] == 'videophy60':
            reuse_first40(output)
        destination = output/stage['name']
        save_json(output/'pipeline_status.json', dict(
            stage=stage['name'].replace('/', '_')+'_generation', goal_achieved=False))
        model, tokenizer, decoder = generate_checkpoint(checkpoint, destination,
            stage['suite'], stage['mode'], stage['cases'],
            model=model, tokenizer=tokenizer, decoder=decoder)
        plan = json.loads((destination/'manifest.json').read_text())
        scoring_done = completed_rows(destination, plan) is not None
        command = [score_python, '-I', '-B', '-u', str(HERE/'evaluate.py'), str(destination)]
        if scoring_done:
            command.append('--summarize-only')
        name = stage['name'].replace('/', '_')+'_scoring'
        save_json(output/'pipeline_status.json', dict(stage=name, goal_achieved=False))
        with (logs/f'{name}.log').open('a') as stream:
            with release_generation_gpu(model, decoder):
                subprocess.run(command, cwd=ROOT, env=score_env, stdout=stream,
                               stderr=subprocess.STDOUT, check=True)
    normal = json.loads((output/'videophy40/scores.json').read_text())['cases']
    controls = {mode: json.loads((output/f'controls/{mode}/scores.json').read_text())['cases']
                for mode in CONTROLS}
    save_json(output/'paired16_scores.json', paired_scores(normal, controls))
    save_json(output/'pipeline_status.json', dict(
        status='requested_scores_complete_visual_review_pending',
        checkpoint=str(checkpoint.resolve()), all600=False, goal_achieved=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    evaluate(args.checkpoint, args.output)


if __name__ == '__main__':
    main()
