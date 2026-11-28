"""Hardware validation, fresh training and original-prompt evaluation on one GPU."""
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--allocation-probe', action='store_true')
    parser.add_argument('--tracked-worker', action='store_true')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if cfg['submission_hold'] or cfg['status'] != 'ready_for_training':
        raise RuntimeError('Finalize the checked design before staging training')
    eid = os.environ.get('DET_EXPERIMENT_ID', 'local')
    allocation = Path(cfg['paths']['experiment_dir'])/'reports/gpu_allocations'/f'{eid}.json'
    if args.allocation_probe:
        from tools.blk_devices import require_training_device
        try:
            require_training_device(allocation)
        except RuntimeError:
            if allocation.is_file() and json.loads(allocation.read_text()).get('accepted') is False:
                return
            raise
        return
    if not args.tracked_worker:
        run = Path(cfg['paths']['run_dir'])
        subprocess.run([sys.executable, '-B', '-u', str(ROOT/'tools/run_recorded.py'),
            '--output', str(run/f'worker_{eid}.jsonl'), '--',
            sys.executable, '-B', '-u', str(Path(__file__).resolve()),
            '--config', str(args.config), '--tracked-worker'], cwd=ROOT, check=True)
        return
    subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()),
                    '--config', str(args.config), '--allocation-probe'], cwd=ROOT, check=True)
    device = json.loads(allocation.read_text())
    if not device['accepted']:
        print('Rejected allocation before foundations: '+', '.join(device['reasons']), flush=True)
        return
    print('Accepted actual device '+device['gpu_uuid'], flush=True)
    from experiments.physical_content_r20i12.physical_content.factory import validate_config
    from experiments.physical_content_r20i12.check_full_model import STATUS, check
    validate_config(cfg)
    report = Path(cfg['validation']['required_full_size_report'])
    if not report.exists():
        check(cfg, report)
        # check() returns metadata only. None of its updated model, optimizer,
        # activations or RNG are used by fresh run_training().
        import torch
        gc.collect()
        torch.cuda.empty_cache()
    checked = json.loads(report.read_text())
    if checked['status'] != STATUS or checked['runtime_configuration'] != cfg:
        raise ValueError('The full-size report belongs to a different candidate')
    # Agent inspection of actual initial RGB precedes formal learning. This
    # bounded review does not request user approval or select an early model.
    release_path = Path(cfg['validation']['initial_RGB_review_release'])
    deadline = time.monotonic() + 15*60
    while not release_path.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError('Initial actual RGB review is pending; no formal training started')
        time.sleep(20)
    release = json.loads(release_path.read_text())
    if (release.get('runtime_configuration') != cfg or release.get('full_size_report') != str(report)
            or release.get('initial_preview_output') != checked['initial_preview_output']
            or release.get('actual_initial_RGB_reviewed') is not True
            or release.get('allow_fresh_training') is not True):
        raise ValueError('Actual initialization RGB review does not match this source')
    run = Path(cfg['paths']['run_dir'])
    latest, final = run/'latest.pt', run/'step0400.pt'
    if final.exists():
        from experiments.physical_content_r20i12.evaluate_run import evaluate
        evaluate(final, run/'evaluation')
        return
    from experiments.physical_content_r20i12.train import run_training
    run_training(cfg, resume=latest if latest.exists() else None, then_evaluate=True)


if __name__ == '__main__':
    main()
