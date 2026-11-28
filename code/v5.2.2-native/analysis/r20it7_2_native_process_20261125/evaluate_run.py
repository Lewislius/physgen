"""Candidate-specific fixed40/60/paired16 driver, using the existing scorer.

No scheduler operations or new scoring rules. The original IT7 driver accepts
--cases; this candidate intentionally exposes only the fixed --paired16 set.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT)]
from experiments.physical_content_r20i7.evaluate_run import (
    CONTROLS, stages, reuse_first40, scoring_environment, paired_scores,
)
from experiments.physical_content_r20i7.runtime import gpu_guard


def commands(checkpoint, destination, step):
    generation = [sys.executable, '-B', '-u', str(HERE/'infer.py'),
        '--checkpoint', str(checkpoint), '--output', str(destination),
        '--suite', step['suite'], '--mode', step['mode']]
    if step['cases'] is not None:
        generation.append('--paired16')
    score_python, score_env = scoring_environment()
    scoring = [score_python, '-I', '-B', '-u',
        str(ROOT/'experiments/physical_content_r20i7/evaluate.py'), str(destination)]
    return (('generation', generation, None), ('scoring', scoring, score_env))


def run_pipeline(checkpoint, output, *, run=subprocess.run):
    checkpoint, output = Path(checkpoint).resolve(), Path(output).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    output.mkdir(parents=True, exist_ok=True)
    logs = output/'logs'
    logs.mkdir(exist_ok=True)
    for step in stages():
        if step['name']=='videophy60':
            reuse_first40(output)
        for kind, command, env in commands(checkpoint, output/step['name'], step):
            name = step['name'].replace('/', '_')+'_'+kind
            (output/'pipeline_status.json').write_text(json.dumps(dict(stage=name, goal_achieved=False)))
            print(name, flush=True)
            with (logs/f'{name}.log').open('a') as stream:
                run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    normal = json.loads((output/'videophy40/scores.json').read_text())['cases']
    controls = {mode: json.loads((output/f'controls/{mode}/scores.json').read_text())['cases']
                for mode in CONTROLS}
    (output/'paired16_scores.json').write_text(json.dumps(paired_scores(normal, controls),
        ensure_ascii=False, indent=2)+'\n')
    (output/'pipeline_status.json').write_text(json.dumps(dict(
        status='requested_scores_complete_visual_review_pending', checkpoint=str(checkpoint),
        full600=False, goal_achieved=False)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--describe', action='store_true')
    args = parser.parse_args()
    if args.describe:
        print(json.dumps(dict(stages=stages(), generation_entry=str(HERE/'infer.py'),
            reuses_first40_videos_and_scores=True, new_normal_videos=60,
            paired_control_videos=48, full600=False, generated=False)))
        return
    gpu_guard()
    run_pipeline(args.checkpoint, args.output)


if __name__=='__main__':
    main()
