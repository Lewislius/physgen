"""Observe IT5 and recover scheduler-confirmed failures."""

import fcntl
import json
import os
import re
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports'
SUBMISSION = REPORTS / 'submission_it5_3.json'
PROGRESS = ROOT / 'progress.json'
RUN = ROOT / 'runs/r20it5_3_visual_read400'
LOG = REPORTS / 'it5_3_monitor.jsonl'
MASTER = ['det', '-m', 'http://10.130.130.5:4096']
STOPPED = {'STATE_COMPLETED', 'STATE_CANCELED', 'STATE_DELETED',
           'STATE_STOPPING_CANCELED', 'STATE_STOPPING_KILLED'}


def read(path):
    if not path.is_file():
        return {}
    return json.loads(path.read_text())


def write(path, data):
    temp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    temp.replace(path)


def log(**record):
    record['utc'] = datetime.now(timezone.utc).isoformat()
    with LOG.open('a') as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + '\n')


def describe(experiment):
    output = subprocess.run(
        [*MASTER, 'experiment', 'describe', str(experiment), '--json'],
        capture_output=True, text=True, check=True, timeout=20
    ).stdout
    entry = json.loads(output)[0]
    return entry.get('experiment', entry)['state']


def interval_seconds(updates):
    return 900 if updates is None or updates < 200 else 1800


def submit_retry(record, failed, gpu, updates):
    # A failed run can leave a partial training log. Keep it with its attempt.
    if RUN.exists() and not (RUN / 'latest.pt').is_file():
        RUN.rename(RUN.with_name(f'{RUN.name}_{failed}_failed'))
    command = [*MASTER, 'experiment', 'create', record['yaml'], record.get('context', record['snapshot'])]
    output = subprocess.run(command, capture_output=True, text=True, timeout=60)
    result = output.stdout + '\n' + output.stderr
    match = re.search(r'Created experiment\s+(\d+)', result, re.I)
    if not match:
        raise RuntimeError(f'Could not verify retry submission: {result.strip()[-400:]}')
    new = int(match[1])
    record['attempts'].append(new)
    record.setdefault('monitor_retries', []).append(dict(
        failed=failed, retry=new, completed_updates=updates, failed_gpu=gpu.get('uuid'),
        resume_checkpoint=(RUN / 'latest.pt').is_file(),
    ))
    record.update(experiment_id=new, trial_id=None, scheduler_state='SUBMITTED',
                  actual_device=None, device_uuid=None, runtime_stage=None,
                  submission_state='submitted_awaiting_actual_device')
    write(SUBMISSION, record)
    return new


def monitor():
    allocation_retries = 0
    while True:
        record = read(SUBMISSION)
        if record.get('automatic_recovery_disabled'):
            log(experiment=record.get('experiment_id'), action='stop_monitor',
                reason=record.get('recovery_stop_reason'))
            return
        experiment = record['experiment_id']
        job = REPORTS / 'jobs' / str(experiment)
        runtime = read(RUN / 'status.json')
        stage = read(job / 'status.json').get('status')
        gpu = read(job / 'gpu.json')
        updates = runtime.get('update')
        try:
            state = describe(experiment)
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError) as error:
            log(experiment=experiment, observation_error=str(error)[:250],
                next_check_minutes=interval_seconds(updates) // 60)
            time.sleep(interval_seconds(updates))
            continue

        if state == 'STATE_ERROR':
            stage_log = job / f'{stage}.log' if stage else None
            if gpu.get('accepted') and stage_log and stage_log.is_file():
                ending = stage_log.read_text(errors='replace')[-12000:]
                if 'Traceback (most recent call last)' in ending:
                    log(experiment=experiment, state=state, action='implementation_review_needed',
                        stage=stage, error_tail=ending[-1500:])
                    return
            try:
                replacement = submit_retry(record, experiment, gpu, updates)
            except (OSError, subprocess.SubprocessError, RuntimeError) as error:
                # With an ambiguous create response, check the scheduler before any new submit.
                log(experiment=experiment, state=state, action='verify_retry_submission',
                    error=str(error)[:500])
                return
            log(experiment=experiment, state=state, updates=updates, retry=replacement)
            rejected = gpu and not gpu.get('accepted')
            allocation_retries = allocation_retries + 1 if rejected else 0
            if allocation_retries < 8:
                time.sleep(35)
                continue
            allocation_retries = 0
            time.sleep(900)
            continue

        if gpu.get('accepted'):
            record.update(actual_device=gpu['actual'], device_uuid=gpu['uuid'],
                          submission_state='accepted_rtx6000')
        if updates is not None and updates > 0:
            record['formal_training_started'] = True
        record.update(scheduler_state=state, runtime_stage=stage)
        write(SUBMISSION, record)

        delay = interval_seconds(updates)
        next_check = (datetime.now(timezone.utc) + timedelta(seconds=delay)).isoformat()
        log(experiment=experiment, state=state, stage=stage, updates=updates,
            has_checkpoint=(RUN / 'latest.pt').is_file(),
            next_check_utc=next_check if state not in STOPPED else None,
            next_check_minutes=delay // 60 if state not in STOPPED else None)
        progress = read(PROGRESS)
        progress.update(experiment_id=experiment, latest_experiment_state=state,
                        full_size_GPU_checked=bool(read(job/'full_model_check.json').get('passed')),
                        runtime_stage=stage, formal_updates=updates or 0,
                        formal_training_started=record.get('formal_training_started', False),
                        actual_device=record.get('actual_device'),
                        device_uuid=record.get('device_uuid'),
                        next_monitor_utc=next_check if state not in STOPPED else None)
        write(PROGRESS, progress)
        if state in STOPPED:
            return
        time.sleep(delay)


if __name__ == '__main__':
    with (REPORTS / 'it5_3_monitor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (REPORTS / 'it5_3_monitor.pid').write_text(f'{os.getpid()}\n')
        monitor()
