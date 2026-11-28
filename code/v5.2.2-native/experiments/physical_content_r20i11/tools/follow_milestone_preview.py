"""Launch the declared two-video preview after the saved step100 exists.

The host observer holds no GPU while waiting. It does not modify training,
select a checkpoint, score videos, or retry an uncertain experiment creation.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import time

HERE = Path(__file__).resolve().parents[1]
DET = '/home/liuzhirui/.local/bin/det'
TERMINAL = {'STATE_COMPLETED', 'STATE_ERROR', 'STATE_CANCELED', 'STATE_DELETED'}
STOPPED = {'canceled', 'stopped_by_user', 'stopped_by_explicit_user_instruction'}


def read(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else {}


def write(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def cli(*arguments, timeout=45):
    result = subprocess.run([DET, '-m', os.environ.get('DET_MASTER',
        'http://10.130.130.5:4096'), *map(str, arguments)],
        capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(result.stderr[-1000:])
    return result.stdout


def observe(registry):
    record = read(registry)
    plan = read(record['plan'])
    training = read(plan['training_registry'])
    if (training.get('stopped_by_user') or training.get('status') in STOPPED
            or not training.get('user_authorized')):
        return dict(status='training_authorization_stopped', terminal=True)
    if (training.get('run_dir') != plan['run_dir']
            or training.get('source') != plan['source']
            or plan['cases'] != ['VP004', 'VP008']
            or Path(plan['checkpoint']) != Path(plan['run_dir']) / 'step0100.pt'
            or record['resource_pool'] not in ('amp-48g', 'ada-48g')
            or record['slots'] != 1):
        raise ValueError('The declared run, milestone or preview budget changed')
    if record.get('experiment_id'):
        response = json.loads(cli('experiment', 'describe', record['experiment_id'], '--json'))
        response = response[0] if isinstance(response, list) else response
        state = response['experiment']['state']
        output = Path(plan['output'])
        complete = [case for case in plan['cases']
            if (output / 'cases' / case / 'planned.mp4').is_file()
            and (output / 'cases' / case / 'planned.json').is_file()]
        preview = read(output / 'preview_status.json')
        ready = state == 'STATE_COMPLETED' and len(complete) == 2 and (
            preview.get('status') == 'generated_pending_actual_visual_review')
        return dict(status=('generated_pending_actual_visual_review' if ready else
                            'preview_requires_review' if state in TERMINAL else
                            'preview_running_or_queued'),
            experiment_id=record['experiment_id'], state=state,
            completed_cases=complete, quality_reviewed=False,
            preview_status=preview.get('status'), terminal=state in TERMINAL)
    pending = registry.parent / 'preview_submission_pending.json'
    if read(pending).get('status') == 'submission_pending':
        return dict(status='uncertain_create_requires_reconciliation', terminal=True,
                    automatic_retry=False)
    checkpoint = Path(plan['checkpoint'])
    if not checkpoint.is_file():
        return dict(status='waiting_for_saved_step0100', terminal=False,
                    training_experiment_id=training.get('experiment_id'),
                    gpu_reserved=False, new_generation=False)
    if not training.get('experiment_id') or checkpoint.stat().st_size == 0:
        raise ValueError('A durable checkpoint must belong to the registered training run')
    # Do not queue a GPU reservation while waiting for a free evaluation card.
    slots = json.loads(cli('slot', 'list', '--json'))
    available = [slot for slot in slots
        if slot.get('resource_pools') == record['resource_pool'] and slot.get('enabled')
        and not slot.get('draining')
        and slot.get('allocation_id') in (None, '', 'FREE')]
    if not available:
        return dict(status='waiting_for_free_48gb_evaluation_card', terminal=False,
                    resource_pool=record['resource_pool'],
                    checkpoint=str(checkpoint), gpu_reserved=False)
    write(pending, dict(status='submission_pending', yaml=record['yaml'],
                        utc=datetime.now(timezone.utc).isoformat()))
    output = cli('experiment', 'create', record['yaml'], record['empty_context'], timeout=120)
    match = re.search(r'Created experiment\s+(\d+)', output, re.IGNORECASE)
    if not match:
        raise RuntimeError('Uncertain create output; reconcile before any retry')
    identifier = int(match.group(1))
    record.update(experiment_id=identifier, status='submitted', submitted=True,
        submitted_utc=datetime.now(timezone.utc).isoformat(),
        training_experiment_id=training['experiment_id'], checkpoint=str(checkpoint),
        experiment_url=f'http://10.130.130.5:4096/det/experiments/{identifier}')
    write(registry, record)
    write(pending, dict(status='registered', experiment_id=identifier))
    return dict(status='submitted', experiment_id=identifier, terminal=False,
                training_modified=False, official_scoring=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registry', type=Path, required=True)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    report = HERE / 'reports/milestone_preview_monitor.json'
    with (args.registry.parent / 'preview_monitor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                result = observe(args.registry)
            except Exception as error:
                result = dict(status='observation_requires_review', error=str(error),
                              terminal=False, automatic_retry=False)
            result.update(utc=datetime.now(timezone.utc).isoformat(),
                          pid=os.getpid(), interval_seconds=60)
            write(report, result)
            print(json.dumps(result, ensure_ascii=False), flush=True)
            if args.once or result.get('terminal'):
                return
            time.sleep(60)


if __name__ == '__main__':
    main()
