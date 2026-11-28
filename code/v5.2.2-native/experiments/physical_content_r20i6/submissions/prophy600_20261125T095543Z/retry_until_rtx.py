"""Keep exactly one evaluation active; retry only confirmed hardware rejection."""
import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import time

HERE = Path(__file__).resolve().parent
RECORD = HERE.parent / 'latest_prophy600.json'
BASE = Path('/home/liuzhirui/Project/physGen/code/v5.2.2-native')
DET = ['/home/liuzhirui/.local/bin/det', '-m', 'http://10.130.130.5:4096']
lock = (HERE / 'retry.lock').open('a')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def report(**values):
    entry = dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(), **values)
    line = json.dumps(entry, ensure_ascii=False)
    print(line, flush=True)
    with (HERE / 'retry_monitor.jsonl').open('a') as stream:
        stream.write(line + '\n')


def save(record):
    for path in (RECORD, HERE / 'submission.json'):
        temporary = path.with_suffix('.tmp.json')
        temporary.write_text(json.dumps(record, indent=2))
        temporary.replace(path)


def command(arguments, timeout=60):
    return subprocess.run(DET + arguments, cwd=BASE, capture_output=True,
                          text=True, timeout=timeout, check=True).stdout


record = json.loads(RECORD.read_text())
last = None
while True:
    experiment_id = record['experiment_id']
    try:
        response = json.loads(command(['experiment', 'describe', str(experiment_id), '--json']))[0]
        experiment = response['experiment']
        state = experiment['state']
        trials = experiment.get('trialIds', [])
        record.update(status=state, last_checked=datetime.datetime.now(datetime.timezone.utc).isoformat())
        if trials:
            record['trial_id'] = trials[0]
        job = Path(record['output']) / 'jobs' / str(experiment_id)
        hardware_file = job / 'hardware.json'
        hardware = json.loads(hardware_file.read_text()) if hardware_file.exists() else None
        if hardware:
            record['hardware'] = hardware
        save(record)
        status = (experiment_id, state, hardware.get('name') if hardware else None)
        if status != last:
            report(experiment_id=experiment_id, state=state, hardware=hardware)
            last = status
        if hardware and hardware.get('accepted') and state not in ('STATE_ERROR', 'STATE_CANCELED'):
            report(event='accepted_rtx6000', experiment_id=experiment_id,
                   trial_id=record.get('trial_id'), hardware=hardware)
            break
        if state in ('STATE_ERROR', 'STATE_CANCELED', 'STATE_COMPLETED'):
            log = job / 'generation.log'
            tail = log.read_text(errors='replace')[-16000:] if log.exists() else ''
            rejected = ((hardware and hardware.get('accepted') is False and
                         'H100' in hardware.get('name', '')) or
                        ('requires one actual RTX6000' in tail and 'received NVIDIA H100' in tail))
            if state != 'STATE_ERROR' or not rejected:
                report(event='stopped_for_non_hardware_result', experiment_id=experiment_id,
                       state=state, generation_tail=tail[-2200:])
                break
            history = record.setdefault('previous_experiments', [])
            if not any(item['id'] == experiment_id for item in history):
                history.append(dict(id=experiment_id, trial=record.get('trial_id'),
                                    state=state, reason='H100 rejected before model load'))
            save(record)
            try:
                created = command(['experiment', 'create', record['config'],
                                   str(HERE.parent / 'context')])
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                report(event='submission_response_uncertain_stop_to_prevent_duplicates',
                       error=type(error).__name__)
                break
            match = re.search(r'Created experiment (\d+)', created)
            if not match:
                report(event='ambiguous_create_response_stop', response=created[-1200:])
                break
            record.update(experiment_id=int(match.group(1)), status='submitted')
            record.pop('hardware', None)
            record.pop('trial_id', None)
            save(record)
            report(event='resubmitted', previous=experiment_id,
                   experiment_id=record['experiment_id'])
        time.sleep(10)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, json.JSONDecodeError) as error:
        report(event='status_query_error_no_duplicate_submit', error=type(error).__name__)
        time.sleep(15)
