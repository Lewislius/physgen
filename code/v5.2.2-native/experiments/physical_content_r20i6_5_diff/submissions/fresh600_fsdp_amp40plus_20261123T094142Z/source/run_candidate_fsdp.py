"""Submit one two-rank preflight or train 200+400 then fixed40/60 and paired controls."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import torch

ROOT = Path(__file__).resolve().parent
BASE = Path('/home/liuzhirui/Project/physGen/code/v5.2.2-native')
PAIRED = [f'VP{i:03d}' for i in (2, 4, 5, 9, 10, 13, 15, 16, 17, 18, 24, 25, 26, 27, 34, 38)]


def stage(name, command, log_root, *, env=None, echo_progress=False):
    path = log_root / f'{name}.log'
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f'stage={name}', flush=True)
    with path.open('a') as log:
        with subprocess.Popen(command, cwd=BASE, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
            recent = []
            for line in process.stdout:
                log.write(line)
                log.flush()
                if echo_progress and (line.startswith('[') or 'preflight_complete' in line):
                    print(line.rstrip(), flush=True)
                recent.append(line.rstrip())
                if len(recent) > 8:
                    recent.pop(0)
            code = process.wait()
    if code:
        print(f'{name} failed: ' + ' | '.join(recent), flush=True)
        raise subprocess.CalledProcessError(code, command)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--preflight-report', type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if cfg['version'] != 'R20IT6_5-DIFF-FSDP' or cfg['distributed']['world_size'] != 2:
        raise ValueError('The two-GPU source/config contract differs')
    if cfg.get('submission_hold') or cfg['status'] != 'ready_for_training':
        raise ValueError('Candidate has not been released for execution')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    devices = visible.split(',') if visible else ['0', '1']
    if torch.cuda.device_count() != 2 or len(devices) != 2 or any(not item.strip() for item in devices):
        raise RuntimeError('Determined must allocate exactly two amp-48g slots on one node')
    run = Path(cfg['paths']['run_dir'])
    run.mkdir(parents=True, exist_ok=True)
    log_root = run / 'jobs' / os.environ.get('DET_EXPERIMENT_ID', 'local')
    torchrun = [sys.executable, '-B', '-u', '-m', 'torch.distributed.run', '--standalone',
                '--nnodes=1', '--nproc_per_node=2', str(ROOT / 'distributed_train.py'),
                '--config', str(args.config)]
    if args.preflight:
        log = stage('fsdp_preflight', torchrun + ['--preflight'], log_root, echo_progress=True)
        if 'preflight_complete' not in log.read_text():
            raise RuntimeError('Two-rank preflight did not complete')
        report = run / 'fsdp_preflight.json'
        report.write_text(json.dumps(dict(status='passed', version=cfg['version'],
                                          world_size=2, no_weights_saved=True), indent=2))
        print(f'preflight_report={report}', flush=True)
        return
    if args.preflight_report is None:
        raise ValueError('A completed two-rank preflight report is required')
    checked = json.loads(args.preflight_report.read_text())
    if checked != dict(status='passed', version=cfg['version'], world_size=2, no_weights_saved=True):
        raise ValueError('Preflight result differs from the formal source')
    final = run / f"step{cfg['train']['max_updates']:04d}.pt"
    if not final.exists():
        command = torchrun.copy()
        latest = run / 'latest.pt'
        if latest.exists():
            command += ['--resume', str(latest)]
        stage('train600_fsdp', command, log_root, echo_progress=True)
    if not final.exists():
        raise FileNotFoundError(final)
    single_gpu = os.environ.copy()
    single_gpu['CUDA_VISIBLE_DEVICES'] = devices[0]
    output = run / 'evaluation'
    python = [sys.executable, '-B', '-u']

    def evaluate(name, suite, mode='normal', cases=None):
        destination = output / name
        command = python + [str(ROOT / 'infer.py'), '--checkpoint', str(final),
                            '--output', str(destination), '--suite', suite, '--mode', mode]
        if cases:
            command += ['--cases', *cases]
        stage(name + '_generation', command, log_root, env=single_gpu)
        score_env = single_gpu.copy()
        for key in tuple(score_env):
            if key.startswith(('PYTHON', 'CONDA')) or key == 'VIRTUAL_ENV':
                score_env.pop(key)
        prefix = '/home/liuzhirui/miniconda3/envs/physvid'
        for key in ('PATH', 'LD_LIBRARY_PATH'):
            score_env[key] = ':'.join(p for p in score_env.get(key, '').split(':')
                                      if p and '/envs/' not in p)
        score_env['PATH'] = prefix + '/bin:' + score_env.get('PATH', '')
        score_env['CONDA_PREFIX'] = prefix
        stage(name + '_scoring', [prefix + '/bin/python', '-I', '-B', '-u',
                                 str(ROOT / 'evaluate.py'), str(destination)], log_root,
              env=score_env)

    evaluate('videophy40', 'videophy40')
    sixty = output / 'videophy60' / 'cases'
    sixty.mkdir(parents=True, exist_ok=True)
    for source in sorted((output / 'videophy40' / 'cases').iterdir()):
        destination = sixty / source.name
        if not destination.exists():
            destination.symlink_to(source.resolve(), target_is_directory=True)
    evaluate('videophy60', 'videophy60')
    for mode in cfg['evaluation']['controls']:
        evaluate('controls/' + mode, 'videophy40', mode, PAIRED)
    (log_root / 'status.json').write_text(json.dumps(dict(status='scores_complete_visual_review_pending',
                                                          full600=False, checkpoint=str(final))))


if __name__ == '__main__':
    main()
