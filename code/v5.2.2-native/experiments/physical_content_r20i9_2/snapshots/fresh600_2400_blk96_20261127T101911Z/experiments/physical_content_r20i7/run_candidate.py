"""Authorized IT7 training followed by fixed40/60 and paired16 evaluation.

This is a command inside an allocated job, not a cluster submission utility.
The candidate remains held until the design and full-size review are complete.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
BASE = Path('/home/liuzhirui/Project/physGen/code/v5.2.2-native')
sys.path[:0] = [str(ROOT.parents[1]),str(BASE)]
from experiments.physical_content_r20i7.evaluate_run import stages, CONTROLS
from experiments.physical_content_r20i7.runtime import gpu_guard


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--describe',action='store_true')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    train = cfg['train']
    if args.describe:
        print(json.dumps(dict(version=cfg['version'],submission_hold=cfg['submission_hold'],submitted=False,
            phases=[train['interface_updates'],train['max_updates']-train['interface_updates']],
            unique_samples=train['unique_samples'],evaluations=stages(),full600=False),ensure_ascii=False))
        return
    if cfg.get('submission_hold',True) or cfg['status'] != 'ready_for_training':
        raise RuntimeError('IT7 is still held for review; no training/evaluation is started')
    if cfg['evaluation']['full600_and_hard180_required']:
        raise ValueError('ALL600 is not part of the currently authorized candidate run')
    if (cfg['evaluation']['controls']!=list(CONTROLS)
            or not all(cfg['evaluation'][key] for key in ('primary40','complete60','paired16'))):
        raise ValueError('Requested evaluation configuration differs from the automatic pipeline')
    gpu_guard()
    run = Path(cfg['paths']['run_dir'])
    checkpoint = run/f'step{train["max_updates"]:04d}.pt'
    command = [sys.executable,'-B','-u']
    # Separate child processes release training parameters, optimizer state and
    # CUDA allocations before inference or AutoEval is loaded.
    if not checkpoint.exists():
        training = command+[str(ROOT/'train.py'),'--config',str(args.config.resolve())]
        if (run/'latest.pt').exists():
            training += ['--resume',str(run/'latest.pt')]
        subprocess.run(training,cwd=BASE,check=True)
    if not checkpoint.is_file() or json.loads((run/'config.json').read_text()) != cfg:
        raise ValueError('Completed checkpoint and requested run configuration disagree')
    subprocess.run(command+[str(ROOT/'evaluate_run.py'),'--checkpoint',str(checkpoint),
        '--output',str(run/'evaluation')],cwd=BASE,check=True)


if __name__ == '__main__':
    main()
