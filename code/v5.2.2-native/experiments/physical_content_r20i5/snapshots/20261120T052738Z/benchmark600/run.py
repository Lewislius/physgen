"""Single-RTX6000 full benchmark entry; no submission or preprocessing service."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from common import SOURCE, gpu_guard, save
from prepare import prepare
sys.path.insert(0, str(SOURCE))
from physical_content.common import load_config
from pipeline import evaluator_environment, run_stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--describe', action='store_true')
    parser.add_argument('--score-only', action='store_true')
    args = parser.parse_args()
    cfg = load_config(args.config)
    protocol, readiness = prepare(cfg)
    workspace = Path(protocol['workspace'])
    plan = dict(candidate='R20IT5', protocol=str(workspace/'protocol.json'),
                source=str(SOURCE), checkpoint=protocol['model']['checkpoint'],
                cases=600, hard_cases=180, output=protocol['output'],
                slots=1, gpu='RTX6000 on blk-96g only', reuse_cache=True,
                new_preprocessing=False, stage='score' if args.score_only else 'generate_then_score')
    if args.describe:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    if cfg['status'] != 'ready_for_training':
        raise ValueError('IT5 submission/execution remains on hold in the configuration')
    if not readiness['checkpoint_present']:
        raise FileNotFoundError(plan['checkpoint'])
    job = workspace / 'jobs' / os.getenv('DET_EXPERIMENT_ID', 'local')
    gpu_guard(job)
    save(job / 'plan.json', plan)
    for stage, command, env in [
        ('generate', [sys.executable, '-I', '-B', '-u', str(ROOT/'generate.py'),
                      '--protocol', plan['protocol']], None),
        ('score', ['/home/liuzhirui/miniconda3/envs/physvid/bin/python', '-I', '-B', '-u',
                   str(ROOT/'evaluate.py'), '--protocol', plan['protocol']], evaluator_environment())]:
        if stage == 'generate' and args.score_only:
            continue
        save(job / 'status.json', dict(plan, stage=stage))
        run_stage(command, job/f'{stage}.log', env)
    save(job / 'status.json', dict(status='scoring_completed', **plan,
                                  actual_video_review='pending', goal_achieved=False))


if __name__ == '__main__':
    main()
