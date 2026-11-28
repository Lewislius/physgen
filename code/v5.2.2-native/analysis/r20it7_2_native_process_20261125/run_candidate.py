"""Held training followed by the candidate's fixed40/60/paired16 evaluation.

This entry runs inside an allocated job; it does not submit one. train.py
retains the candidate release check. No evaluation follows failed training.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def execution_plan(config, cfg, resume=None):
    run = Path(cfg['paths']['run_dir'])
    training = [sys.executable, '-B', '-u', str(HERE/'train.py'), '--config', str(config)]
    if resume is not None:
        training += ['--resume', str(resume)]
    evaluation = [sys.executable, '-B', '-u', str(HERE/'evaluate_run.py'),
        '--checkpoint', str(run/f'step{cfg["train"]["max_updates"]:04d}.pt'),
        '--output', str(run/'evaluation')]
    return training, evaluation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=HERE/'candidate.json')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--describe', action='store_true')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    training, evaluation = execution_plan(args.config.resolve(), cfg, args.resume)
    if args.describe:
        print(json.dumps(dict(submission_hold=cfg.get('submission_hold', True),
            stages=[training, evaluation], formal_training_started=False)))
        return
    subprocess.run(training, cwd=ROOT, check=True)
    subprocess.run(evaluation, cwd=ROOT, check=True)


if __name__=='__main__':
    main()
