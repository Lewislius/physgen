"""Run already-authorized controls with frozen IT6.2 code, then publish complete suites.

The running main job is untouched. Exclusive symlink creation publishes only
fully generated/scored suites; an existing main-job destination is never replaced.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def validate_suite(folder, checkpoint, cfg, mode):
    plan = json.loads((folder / 'manifest.json').read_text())
    score = json.loads((folder / 'scores.json').read_text())
    generation = json.loads((folder / 'generation_status.json').read_text())
    expected = cfg['evaluation']['paired_case_ids']
    if ([row['id'] for row in plan['cases']] != expected
            or {row['id'] for row in score['cases']} != set(expected)
            or len(score['cases']) != 16
            or generation['status'] != 'completed'):
        raise ValueError('Incomplete or mismatched paired suite')
    for record in (plan, score):
        if (record['checkpoint'] != str(checkpoint.resolve())
                or record['revision'] != cfg['version']
                or record['mode'] != mode):
            raise ValueError('Control identity differs from the main job')
    for case in expected:
        video = folder / 'cases' / case / 'planned.mp4'
        metadata = json.loads(video.with_suffix('.json').read_text())
        if (not video.is_file() or metadata['mode'] != mode
                or metadata['checkpoint'] != str(checkpoint.resolve())
                or metadata['revision'] != cfg['version']):
            raise ValueError('Video provenance differs from the declared control')


def publish_complete(folder, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        destination.symlink_to(folder.resolve(), target_is_directory=True)
    except FileExistsError:
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--modes', nargs='+', default=['temporal_off', 'local_off'])
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if any(mode not in cfg['evaluation']['paired_modes'] for mode in args.modes):
        raise ValueError('Only existing authorized modes may be scheduled')
    sys.path.insert(0, str(args.snapshot))
    from runtime import gpu_guard
    gpu = gpu_guard()
    checkpoint = args.run_dir / 'step0400.pt'
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    job_id = os.environ.get('DET_EXPERIMENT_ID', 'local')
    root = args.run_dir / 'parallel_controls' / job_id
    root.mkdir(parents=True, exist_ok=True)
    (root / 'runtime.json').write_text(json.dumps({'gpu': gpu, 'snapshot': str(args.snapshot),
        'checkpoint': str(checkpoint), 'modes': args.modes, 'model_changed': False}, indent=2) + '\n')
    base = Path('/home/liuzhirui/Project/physGen/code/v5.2.2-native')
    env = os.environ.copy()
    for key in tuple(env):
        if key.startswith(('PYTHON', 'CONDA')) or key == 'VIRTUAL_ENV':
            env.pop(key)
    prefix = '/home/liuzhirui/miniconda3/envs/physvid'
    for key in ('PATH', 'LD_LIBRARY_PATH'):
        env[key] = ':'.join(p for p in env.get(key, '').split(':') if p and '/envs/' not in p)
    env['PATH'] = prefix + '/bin:' + env['PATH']
    env['CONDA_PREFIX'] = prefix
    results = []
    for mode in args.modes:
        destination = args.run_dir / 'evaluation' / 'controls' / mode
        if os.path.lexists(destination):
            results.append({'mode': mode, 'status': 'main_job_already_owns_destination'})
            continue
        folder = root / mode
        with (root / (mode + '_generation.log')).open('a') as log:
            subprocess.run([sys.executable, '-B', '-u', str(args.snapshot / 'infer.py'),
                '--checkpoint', str(checkpoint), '--output', str(folder), '--suite', 'videophy40',
                '--mode', mode, '--cases', *cfg['evaluation']['paired_case_ids']],
                cwd=base, stdout=log, stderr=subprocess.STDOUT, check=True)
        with (root / (mode + '_scoring.log')).open('a') as log:
            subprocess.run([prefix + '/bin/python', '-I', '-B', '-u',
                str(args.snapshot / 'evaluate.py'), str(folder)], cwd=base, env=env,
                stdout=log, stderr=subprocess.STDOUT, check=True)
        validate_suite(folder, checkpoint, cfg, mode)
        published = publish_complete(folder, destination)
        results.append({'mode': mode, 'status': 'published' if published else 'preserved_staging_main_owns_destination',
                        'source': str(folder), 'destination': str(destination)})
        (root / 'status.json').write_text(json.dumps({'results': results}, indent=2) + '\n')
        print(json.dumps(results[-1]), flush=True)
    (root / 'status.json').write_text(json.dumps({'status': 'completed', 'results': results}, indent=2) + '\n')


if __name__ == '__main__':
    main()
