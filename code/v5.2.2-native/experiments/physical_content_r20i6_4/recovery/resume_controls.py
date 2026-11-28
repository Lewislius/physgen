"""Resume incomplete paired controls using the immutable training snapshot."""
import json
import os
from pathlib import Path
import subprocess
import sys

BASE = Path('/home/liuzhirui/Project/physGen/code/v5.2.2-native')
SOURCE = BASE / 'experiments/physical_content_r20i6_4/snapshots/20261122T145017Z'
sys.path.insert(0, str(SOURCE))
from runtime import gpu_guard, source_contract


def main():
    config_path = SOURCE / 'configs/r20it6_4.json'
    cfg = json.loads(config_path.read_text())
    run = Path(cfg['paths']['run_dir'])
    checkpoint = run / 'step0600.pt'
    original_job = run / 'jobs/71574'
    report = json.loads((original_job / 'full_size_check.json').read_text())
    if report['source_contract'] != source_contract(cfg):
        raise ValueError('Original training source has changed')
    if not checkpoint.is_file() or cfg['train']['max_updates'] != 600:
        raise ValueError('Final 600-step checkpoint is required')
    for suite, count in (('videophy40', 40), ('videophy60', 60)):
        scored = json.loads((run / 'evaluation' / suite / 'scores.json').read_text())
        if (scored.get('checkpoint') != str(checkpoint.resolve())
                or scored.get('summary', {}).get('count') != count):
            raise ValueError(f'Completed {suite} scores have wrong provenance')
    gpu_guard()
    job = run / 'jobs' / os.environ.get('DET_EXPERIMENT_ID', 'local_recovery')
    job.mkdir(parents=True, exist_ok=True)
    output = run / 'evaluation'
    paired = [f'VP{i:03d}' for i in (2, 4, 5, 9, 10, 13, 15, 16, 17, 18, 24, 25, 26, 27, 34, 38)]
    python = [sys.executable, '-B', '-u']

    def stage(name, command, env=None):
        path = job / (name + '.log')
        path.parent.mkdir(parents=True, exist_ok=True)
        print(json.dumps(dict(stage=name)), flush=True)
        with path.open('a') as log:
            subprocess.run(command, cwd=BASE, env=env, stdout=log,
                           stderr=subprocess.STDOUT, check=True)

    for mode in cfg['evaluation']['controls']:
        destination = output / 'controls' / mode
        scored_path = destination / 'scores.json'
        if scored_path.is_file():
            scored = json.loads(scored_path.read_text())
            if (scored.get('mode') != mode or scored.get('checkpoint') != str(checkpoint.resolve())
                    or scored.get('summary', {}).get('count') != len(paired)
                    or {row['id'] for row in scored.get('cases', [])} != set(paired)):
                raise ValueError(f'Existing control scores have wrong provenance: {mode}')
            print(json.dumps(dict(skipped_completed=mode)), flush=True)
            continue
        command = python + [str(SOURCE / 'infer.py'), '--checkpoint', str(checkpoint),
                            '--output', str(destination), '--suite', 'videophy40',
                            '--mode', mode, '--cases', *paired]
        stage('controls/' + mode + '_generation', command)
        env = os.environ.copy()
        for key in tuple(env):
            if key.startswith(('PYTHON', 'CONDA')) or key == 'VIRTUAL_ENV':
                env.pop(key)
        prefix = '/home/liuzhirui/miniconda3/envs/physvid'
        for key in ('PATH', 'LD_LIBRARY_PATH'):
            env[key] = ':'.join(p for p in env.get(key, '').split(':') if p and '/envs/' not in p)
        env['PATH'] = prefix + '/bin:' + env['PATH']
        env['CONDA_PREFIX'] = prefix
        stage('controls/' + mode + '_scoring',
              [prefix + '/bin/python', '-I', '-B', '-u', str(SOURCE / 'evaluate.py'),
               str(destination)], env)
    (job / 'status.json').write_text(json.dumps(dict(status='controls_complete',
        checkpoint=str(checkpoint.resolve()), full600=False, goal_achieved=False)))


if __name__ == '__main__':
    main()
