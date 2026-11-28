"""Monitor the authorized IT12 job without depending on another experiment.

The frozen training source and configuration are never edited. Recovery is
limited to verified pre-load GPU rejections and non-OOM worker SIGKILL with a
new durable checkpoint. User cancellations and unexplained failures stop here.
"""
import argparse
from datetime import datetime, timedelta, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import time


DET = '/home/liuzhirui/.local/bin/det'
HERE = Path(__file__).resolve().parents[1]
TERMINAL = {'STATE_COMPLETED', 'STATE_CANCELED', 'STATE_ERROR', 'STATE_DELETED'}


def utc():
    return datetime.now(timezone.utc)


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return {} if default is None else default


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def tail(path, size=65536):
    try:
        with Path(path).open('rb') as stream:
            stream.seek(max(0, Path(path).stat().st_size-size))
            text = stream.read().decode(errors='replace')
        rows = []
        for line in text.splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
        return rows
    except FileNotFoundError:
        return []


def cli(*args, timeout=90):
    result = subprocess.run([DET, '-m', os.environ.get('DET_MASTER',
                            'http://10.130.130.5:4096'), *map(str, args)],
                            capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(result.stderr[-2000:])
    return result.stdout


def describe(experiment_id):
    response = json.loads(cli('experiment', 'describe', experiment_id, '--json'))
    if isinstance(response, list):
        if len(response) != 1:
            raise ValueError('Expected one authoritative experiment response')
        response = response[0]
    return response['experiment']


def allowed(record):
    return (record.get('user_authorized') is True
            and record.get('version') == 'R20IT12'
            and record.get('automatic_resume_authorized', True)
            and not record.get('stopped_by_user', False)
            and record.get('status') not in {'stopped_by_explicit_user_instruction',
                                            'stopped_by_user', 'canceled'})


def checkpoint(record):
    path = Path(record['run_dir'])/'latest.pt'
    if not path.is_file():
        return {}
    stat = path.stat()
    signature = [stat.st_ino, stat.st_mtime_ns, stat.st_size]
    if record.get('saved_checkpoint_signature') == signature:
        return dict(saved_update=record.get('saved_update', 0),
                    saved_cursor=record.get('saved_cursor', 0),
                    saved_checkpoint_signature=signature)
    # mmap reads metadata without copying the parameter/optimizer archive.
    import torch
    saved = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    config = read(record['config'])
    if (saved['train'] != config['train'] or saved['loss'] != config['loss']
            or saved['cursor'] != saved['update']*config['train']['gradient_accumulation']):
        raise ValueError('Durable checkpoint does not match the frozen configuration')
    result = dict(saved_update=int(saved['update']), saved_cursor=int(saved['cursor']),
                  saved_checkpoint_signature=signature,
                  saved_checkpoint_confirmed_utc=utc().isoformat())
    del saved
    return result


def oom_kills(row):
    return int(dict(line.split() for line in row.get('memory.events', '').splitlines())
               .get('oom_kill', '0'))


def attempt_progress(record, rows):
    """Do not report the failed attempt's unsaved steps as resumed progress."""
    run = Path(record['run_dir'])
    saved_update = int(record.get('saved_update', 0))
    worker = run/f"worker_{record['experiment_id']}.jsonl"
    try:
        with worker.open() as stream:
            started = json.loads(stream.readline())
        current_log = (started.get('kind') == 'start'
                       and (run/'train.jsonl').stat().st_mtime >= started['unix'])
    except (FileNotFoundError, ValueError, KeyError):
        current_log = False
    update = int(rows[-1].get('update', 0)) if rows else 0
    return (update if current_log else saved_update), current_log


def recovery_reason(record, state):
    if not allowed(record) or state not in {'STATE_COMPLETED', 'STATE_ERROR'}:
        return None
    experiment_id = record['experiment_id']
    marker = read(HERE/'reports/gpu_allocations'/f'{experiment_id}.json')
    if (marker.get('model_loaded') is False and
            (marker.get('wrong_h100') or marker.get('excluded_device'))):
        return 'verified_preload_gpu_rejection'
    rows = tail(Path(record['run_dir'])/f'worker_{experiment_id}.jsonl')
    endings = [row for row in rows if row.get('kind') == 'exit']
    if not endings or endings[-1].get('terminating_signal') != 9:
        return None
    ending = endings[-1]
    # The worker cgroup starts at zero in this experiment. A missing counter
    # does not establish non-OOM termination.
    if 'memory.events' not in ending or oom_kills(ending) != 0:
        return None
    signature = record.get('saved_checkpoint_signature')
    if (record.get('saved_update', 0) > 0 and signature
            and signature != record.get('last_recovered_checkpoint_signature')):
        return 'verified_non_oom_worker_sigkill_with_new_checkpoint'
    return None


def recover(record, registry, reason):
    config = read(record['config'])
    job = read(record['yaml'])
    if (config['train']['max_updates'] != 400
            or config['train']['gradient_accumulation'] != 4
            or config['train']['unique_samples'] != 1600
            or config['evaluation']['primary_prompt_variant'] != 'original'
            or job['resources']['resource_pool'] != 'blk-96g'
            or job['resources']['slots_per_trial'] != 1):
        raise ValueError('Recovery would change the authorized budget or protocol')
    attempt = Path(record['yaml']).parent/'recovery_pending.json'
    if read(attempt).get('status') == 'submission_pending':
        raise RuntimeError('An earlier create result is uncertain; reconcile it before retrying')
    write(attempt, dict(status='submission_pending', old_id=record['experiment_id'],
                        reason=reason, utc=utc().isoformat()))
    # Preserve this pending marker on timeout: never guess that create failed.
    output = cli('experiment', 'create', record['yaml'], record['empty_context'], timeout=120)
    match = re.search(r'Created experiment\s+(\d+)', output, re.IGNORECASE)
    if not match:
        raise RuntimeError('Create output needs reconciliation; no second submission allowed')
    replacement = int(match.group(1))
    if reason.startswith('verified_non_oom'):
        record['interrupted_update'] = record.get('completed_updates', 0)
    record.setdefault('previous_experiment_ids', []).append(record['experiment_id'])
    record.update(experiment_id=replacement, trial_ids=[], state='STATE_QUEUED',
                  status='queued', submitted_utc=utc().isoformat(),
                  allocation_verified=False,
                  experiment_url=f'http://10.130.130.5:4096/det/experiments/{replacement}',
                  last_recovery_reason=reason,
                  completed_updates=record.get('saved_update', 0))
    if reason.startswith('verified_non_oom'):
        record['last_recovered_checkpoint_signature'] = record['saved_checkpoint_signature']
    write(registry, record)
    write(attempt, dict(status='registered', experiment_id=replacement,
                        reason=reason, utc=utc().isoformat()))
    return record


def observe(registry):
    record = read(registry)
    if not allowed(record):
        return None
    experiment = describe(record['experiment_id'])
    state = experiment['state']
    run = Path(record['run_dir'])
    rows = tail(run/'train.jsonl')
    allocation = read(HERE/'reports/gpu_allocations'/f"{record['experiment_id']}.json")
    record.update(checkpoint(record))
    update, current_log = attempt_progress(record, rows)
    # A replacement may still be queued or checking its GPU, even when the
    # shared log contains hundreds of updates from the terminated attempt.
    interval = 1200 if update >= 60 and current_log and allocation.get('accepted') else 45
    pipeline = read(run/'evaluation/pipeline_status.json')
    status = ('requested_scores_complete_visual_review_pending'
              if pipeline.get('status') == 'requested_scores_complete_visual_review_pending'
              else ('evaluation' if update >= 400 else 'training'))
    if update < 400 and not current_log and state not in TERMINAL:
        status = ('queued' if state == 'STATE_QUEUED' else
                  'restoring_training' if record.get('saved_update', 0) else
                  'full_size_check' if not Path(record['required_full_size_report']).is_file()
                  else 'initializing_formal_training')
    if state in TERMINAL:
        status = 'canceled' if state == 'STATE_CANCELED' else (
            status if state == 'STATE_COMPLETED' else 'failure_requires_review')
    record.update(state=state, trial_ids=experiment.get('trialIds', []),
                  completed_updates=update, actual_gpu=allocation.get('gpu'),
                  actual_gpu_uuid=allocation.get('gpu_uuid'),
                  allocation_verified=bool(allocation.get('accepted')),
                  formal_training_started=update > 0,
                  current_attempt_training_log=current_log,
                  checked_utc=utc().isoformat(), status=status,
                  monitor_script=str(Path(__file__).resolve()))
    reason = recovery_reason(record, state)
    write(registry, record)
    monitor = dict(utc=utc().isoformat(), experiment_id=record['experiment_id'],
                   pid=os.getpid(), status=status, state=state,
                   trial_ids=record['trial_ids'], actual_gpu=record['actual_gpu'],
                   update=update, saved_update=record.get('saved_update', 0),
                   current_attempt_training_log=current_log,
                   saved_cursor=record.get('saved_cursor', 0), evaluation=pipeline,
                   recovery_reason=reason, goal_achieved=False,
                   next_check_utc=(utc()+timedelta(seconds=interval)).isoformat())
    write(HERE/'reports/current_training_monitor.json', monitor)
    with (Path(record['yaml']).parent/'monitor.jsonl').open('a') as stream:
        stream.write(json.dumps(monitor, ensure_ascii=False)+'\n')
    print(json.dumps(monitor, ensure_ascii=False), flush=True)
    if reason:
        recover(record, registry, reason)
        return 45
    return None if state in TERMINAL else interval


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('registry', type=Path)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    record = read(args.registry)
    lock_path = Path(record['yaml']).parent/'follow.lock'
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        while True:
            try:
                delay = observe(args.registry)
            except Exception as error:
                # Read/observation failures cannot authorize job creation.
                write(HERE/'reports/monitor_observation_error.json',
                      dict(utc=utc().isoformat(), error=str(error),
                           monitor_pid=os.getpid(), automatic_restart_performed=False))
                print(f'Observation needs retry: {error}', flush=True)
                delay = 60
            if args.once or delay is None:
                break
            deadline = time.monotonic()+delay
            while time.monotonic() < deadline:
                if not allowed(read(args.registry)):
                    return
                request = Path(read(args.registry)['yaml']).parent/'observe_now.json'
                if request.is_file():
                    request.unlink(missing_ok=True)
                    break
                time.sleep(min(30, max(0, deadline-time.monotonic())))


if __name__ == '__main__':
    main()
