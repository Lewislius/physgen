"""Check the frozen candidate, train fresh, then evaluate original prompts."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--allocation-probe', action='store_true')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if cfg['submission_hold'] or cfg['status'] != 'ready_for_training':
        raise RuntimeError('IT11 remains an unsubmitted development candidate')
    eid = os.environ.get('DET_EXPERIMENT_ID', 'local')
    allocation = Path(cfg['paths']['experiment_dir'])/'reports/gpu_allocations'/f'{eid}.json'
    if args.allocation_probe:
        from tools.blk_devices import require_training_device
        try:
            require_training_device(allocation)
        except RuntimeError:
            # A recorded explicit device rejection is a completed allocation
            # attempt, not a failed model training. The host reconciles/retries.
            if allocation.is_file() and json.loads(allocation.read_text()).get('accepted') is False:
                return
            raise
        return
    subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()),
                    '--config', str(args.config), '--allocation-probe'], cwd=ROOT, check=True)
    device = json.loads(allocation.read_text())
    if not device['accepted']:
        print('Rejected allocation before loading foundations: '+', '.join(device['reasons']), flush=True)
        return
    print('Accepted actual device '+device['gpu_uuid'], flush=True)
    from experiments.physical_content_r20i11.physical_content.factory import validate_config
    from experiments.physical_content_r20i11.check_full_model import STATUS
    validate_config(cfg)
    report = Path(cfg['validation']['required_full_size_report'])
    if not report.exists():
        subprocess.run([sys.executable, '-B', '-u', str(HERE/'check_full_model.py'),
                        '--config', str(args.config), '--output', str(report)], cwd=ROOT, check=True)
    checked = json.loads(report.read_text())
    if checked['status'] != STATUS or checked['runtime_configuration'] != cfg:
        raise ValueError('The full-size check used a different frozen candidate')
    run = Path(cfg['paths']['run_dir'])
    latest, final = run/'latest.pt', run/'step0400.pt'
    if not final.exists():
        training = [sys.executable, '-B', '-u', str(HERE/'train.py'), '--config', str(args.config)]
        if latest.exists():
            training += ['--resume', str(latest)]
        subprocess.run([sys.executable, '-B', '-u', str(ROOT/'tools/run_recorded.py'),
                        '--output', str(run/f'worker_{eid}.jsonl'), '--', *training], cwd=ROOT, check=True)
    subprocess.run([sys.executable, '-B', '-u', str(HERE/'evaluate_run.py'),
        '--checkpoint', str(final), '--output', str(run/'evaluation')], cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
