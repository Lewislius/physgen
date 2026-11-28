"""Final40, reuse+20/full60, then only the five declared paired16 controls."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.physical_content_r20i7.evaluate_run import reuse_first40, scoring_environment, paired_scores
from experiments.physical_content_r20i7.infer import save_json
from experiments.physical_content_r20i10.evaluation_inputs import PAIRED

CONTROLS = ('off', 'reasoning_swapped', 'source_mean_values',
            'physical_attention_off', 'physical_features_off')


def stages():
    return [dict(name=suite, suite=suite, mode='normal', cases=None)
            for suite in ('videophy40', 'videophy60')] + [
        dict(name=f'controls/{mode}', suite='videophy40', mode=mode, cases=list(PAIRED))
        for mode in CONTROLS]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    import torch
    from experiments.physical_content_r20i10.infer import checkpoint_config
    record = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    cfg = checkpoint_config(record)
    del record
    if cfg['evaluation']['controls'] != list(CONTROLS):
        raise ValueError('Undeclared attribution conditions')
    logs = args.output/'logs'
    logs.mkdir(parents=True, exist_ok=True)
    score_python, score_env = scoring_environment()
    for stage in stages():
        if stage['suite'] == 'videophy60':
            reuse_first40(args.output)
        destination = args.output/stage['name']
        generation = [sys.executable, '-B', '-u', str(HERE/'infer.py'),
            '--checkpoint', str(args.checkpoint), '--output', str(destination),
            '--suite', stage['suite'], '--mode', stage['mode']]
        if stage['cases']:
            generation += ['--cases', *stage['cases']]
        scoring = [score_python, '-I', '-B', '-u', str(ROOT/'experiments/physical_content_r20i7/evaluate.py'),
                   str(destination)]
        for kind, command, env in (('generation', generation, None), ('scoring', scoring, score_env)):
            name = stage['name'].replace('/', '_') + '_' + kind
            save_json(args.output/'pipeline_status.json', dict(stage=name, goal_achieved=False))
            print(name, flush=True)
            with (logs/f'{name}.log').open('a') as stream:
                subprocess.run(command, cwd=ROOT, env=env, stdout=stream,
                               stderr=subprocess.STDOUT, check=True)
    normal = json.loads((args.output/'videophy40/scores.json').read_text())['cases']
    controls = {mode: json.loads((args.output/f'controls/{mode}/scores.json').read_text())['cases']
                for mode in CONTROLS}
    save_json(args.output/'paired16_scores.json', paired_scores(normal, controls))
    save_json(args.output/'pipeline_status.json', dict(
        status='requested_scores_complete_visual_review_pending', all600=False, goal_achieved=False))


if __name__ == '__main__':
    main()
