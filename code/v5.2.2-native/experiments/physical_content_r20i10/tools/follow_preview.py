"""Submit one milestone preview after a durable checkpoint exists, without a GPU wait job."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import time

DET = '/home/liuzhirui/.local/bin/det'


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def readiness(plan, training, preview, checkpoint_exists, training_update):
    if preview.get('experiment_id') or preview.get('status') in ('submission_pending', 'stopped'):
        return 'done'
    if (training.get('run_dir') != plan['run_dir'] or training.get('source') != plan['source']
            or not training.get('user_authorized') or training.get('stopped_by_user')
            or training.get('status') in ('canceled', 'stopped_by_user',
                                         'stopped_by_explicit_user_instruction')):
        return 'stopped'
    return 'ready' if checkpoint_exists and training_update >= 100 else 'waiting'


def cli(*args):
    result = subprocess.run([DET, '-m', os.environ.get('DET_MASTER', 'http://10.130.130.5:4096'),
                             *map(str, args)], capture_output=True, text=True, timeout=120)
    if result.returncode:
        raise RuntimeError(result.stderr[-1200:])
    return result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path)
    args = parser.parse_args()
    plan = read(args.plan)
    marker = args.plan.with_name('submission.json')
    with args.plan.with_name('watch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            training = read(plan['training_registry'])
            previous = read(marker) if marker.exists() else {}
            status = Path(plan['run_dir']) / 'status.json'
            update = read(status).get('update', 0) if status.exists() else 0
            action = readiness(plan, training, previous, Path(plan['checkpoint']).is_file(), update)
            if action == 'done':
                return
            if action == 'stopped':
                write(marker, dict(status='stopped', reason='training changed or stopped',
                                   utc=datetime.now(timezone.utc).isoformat()))
                return
            if action == 'ready':
                response = json.loads(cli('experiment', 'describe', training['experiment_id'], '--json'))
                experiment = (response[0] if isinstance(response, list) else response)['experiment']
                if experiment['state'] not in ('STATE_RUNNING', 'STATE_COMPLETED'):
                    time.sleep(45)
                    continue
                # A timeout must be reconciled, never blindly submitted again.
                write(marker, dict(status='submission_pending', plan=str(args.plan),
                                   training_experiment=training['experiment_id'],
                                   utc=datetime.now(timezone.utc).isoformat()))
                output = cli('experiment', 'create', plan['yaml'], plan['empty_context'])
                match = re.search(r'Created experiment\s+(\d+)', output, re.I)
                if not match:
                    raise RuntimeError('Create result requires reconciliation before any retry')
                identifier = int(match.group(1))
                record = dict(status='submitted', experiment_id=identifier, plan=str(args.plan),
                              experiment_url=f'http://10.130.130.5:4096/det/experiments/{identifier}',
                              training_experiment=training['experiment_id'],
                              utc=datetime.now(timezone.utc).isoformat())
                write(marker, record)
                print(json.dumps(record), flush=True)
                return
            time.sleep(45)


if __name__ == '__main__':
    main()
