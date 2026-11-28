"""Dispatch only the four predeclared workers after400 and a real48GB preview."""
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


def readiness(record, training):
    if record.get('quality_review_hold') is True:
        return 'waiting_for_observed_quality_failure_diagnosis_and_final400_review'
    run = Path(record['run_dir'])
    if not (run / 'step0400.pt').is_file():
        return 'waiting_for_saved_final400'
    report = read(training['required_full_size_report'])
    if report.get('status') != 'passed_actual_full_size_IT11_joint_generation':
        return 'waiting_for_actual_full_size_proof'
    preview = read(record['preview_registry'])
    if preview.get('source') != record['source'] or preview.get('run_dir') != record['run_dir']:
        raise ValueError('The step100 preview belongs to another selected run')
    plan = read(preview['plan'])
    proof = read(Path(plan['output']) / 'preview_status.json')
    if (proof.get('status') != 'generated_pending_actual_visual_review'
            or proof.get('checkpoint') != str(run / 'step0100.pt')
            or proof.get('cases') != ['VP004', 'VP008']):
        return 'waiting_for_actual48gb_inference_proof'
    return None


def targets_started(record, worker):
    evaluation = Path(record['run_dir']) / 'evaluation'
    return all((evaluation / ('videophy60' if task == 'normal20'
                             else f'controls/{task}')).exists()
               for task in worker['tasks'])


def create_worker(record, worker):
    directory = Path(worker['yaml']).parent
    pending = directory / 'create_pending.json'
    previous = read(pending)
    if previous.get('status') == 'submission_pending':
        worker.update(status='uncertain_create_requires_reconciliation', automatic_retry=False)
        return
    if (previous.get('status') == 'registered' and previous.get('experiment_id')
            and previous['experiment_id'] not in worker.get('previous_experiment_ids', [])):
        # A host restart may happen after create succeeded but before the
        # main registry was replaced. Adopt its handle instead of duplicating.
        worker.update(experiment_id=previous['experiment_id'],
                      status='registered_handle_reconciled', state='STATE_UNKNOWN', terminal=False)
        return
    write(pending, dict(status='submission_pending', yaml=worker['yaml'],
                        utc=datetime.now(timezone.utc).isoformat()))
    output = cli('experiment', 'create', worker['yaml'], worker['empty_context'], timeout=120)
    match = re.search(r'Created experiment\s+(\d+)', output, re.IGNORECASE)
    if not match:
        raise RuntimeError('Reconcile uncertain creation before another request')
    identifier = int(match.group(1))
    worker.update(experiment_id=identifier, status='submitted', state='STATE_QUEUED', terminal=False,
        submitted_utc=datetime.now(timezone.utc).isoformat())
    write(pending, dict(status='registered', experiment_id=identifier))


def observe(registry):
    record = read(registry)
    training = read(record['training_registry'])
    stopped = (not training.get('user_authorized') or training.get('stopped_by_user')
               or training.get('status') in STOPPED)
    if (training['source'] != record['source'] or training['run_dir'] != record['run_dir']
            or record['maximum_auxiliary_gpus'] != 4 or len(record['workers']) != 4
            or any(worker['slots'] != 1 or worker['resource_pool'] != 'ada-48g'
                   for worker in record['workers'])):
        raise ValueError('The declared source, run or GPU budget changed')
    tasks = [task for worker in record['workers'] for task in worker['tasks']]
    expected = {'normal20', 'off', 'reasoning_swapped', 'source_mean_values',
                'physical_video_context_off', 'physical_ffn_off'}
    if len(tasks) != 6 or set(tasks) != expected:
        raise ValueError('Each declared task must be assigned exactly once')
    gate = readiness(record, training)
    pending_records = [read(Path(worker['yaml']).parent / 'create_pending.json')
                       for worker in record['workers']]
    if (gate and not stopped and not any(worker.get('experiment_id') for worker in record['workers'])
            and not any(item.get('status') in ('submission_pending', 'registered')
                        for item in pending_records)):
        return dict(status=gate, terminal=False, gpu_reserved=False)
    observations = []
    for worker in record['workers']:
        if not worker.get('experiment_id'):
            pending = read(Path(worker['yaml']).parent / 'create_pending.json')
            existing = pending.get('experiment_id')
            if (pending.get('status') == 'registered' and existing
                    and existing not in worker.get('previous_experiment_ids', [])):
                # Reconciliation does not create work, even after a stop.
                worker.update(experiment_id=existing,
                              status='registered_handle_reconciled', state='STATE_UNKNOWN', terminal=False)
            elif pending.get('status') == 'submission_pending':
                worker.update(status='uncertain_create_requires_reconciliation',
                              terminal=False, automatic_retry=False)
            elif stopped:
                worker.update(status='not_submitted_authorization_stopped', terminal=True)
            elif targets_started(record, worker):
                worker.update(status='canonical_tasks_already_started', terminal=True)
            elif gate is None:
                create_worker(record, worker)
                record['submitted'] = any(item.get('experiment_id') for item in record['workers'])
                write(registry, record)
            observations.append(dict(group=worker['group'], status=worker['status'],
                                     experiment_id=worker.get('experiment_id')))
            continue
        identifier = worker['experiment_id']
        try:
            response = json.loads(cli('experiment', 'describe', identifier, '--json'))
            response = response[0] if isinstance(response, list) else response
            state = response['experiment']['state']
        except Exception as error:
            # Keep the same handle. A timeout cannot authorize replacement.
            observations.append(dict(group=worker['group'], experiment_id=identifier,
                                     status='observation_unknown', error=str(error), terminal=False))
            continue
        status = read(Path(record['run_dir']) / 'evaluation/early_final400' /
                      f"{worker['group']}_status.json")
        matching_status = status.get('experiment_id') == identifier
        rejected = matching_status and status.get('status') == 'preload_gpu_rejected'
        if (state in TERMINAL and rejected and status.get('model_loaded') is False
                and len(worker.get('previous_experiment_ids', [])) < 3
                and not stopped and gate is None and not targets_started(record, worker)):
            worker.setdefault('previous_experiment_ids', []).append(identifier)
            worker.pop('experiment_id')
            worker.update(status='verified_preload_gpu_rejection', terminal=False)
            create_worker(record, worker)
        else:
            worker.update(state=state, terminal=state in TERMINAL,
                status=(status.get('status', 'completed_without_worker_status')
                        if state == 'STATE_COMPLETED' and matching_status else
                        'requires_review' if state in ('STATE_ERROR', 'STATE_DELETED') else state))
        current_id = worker.get('experiment_id')
        observations.append(dict(group=worker['group'], experiment_id=current_id,
            state=state if current_id == identifier else worker.get('state'),
            status=worker['status'], terminal=worker.get('terminal', False),
            previous_observation=(dict(experiment_id=identifier, state=state)
                                  if current_id != identifier else None),
            worker_status=status if matching_status and current_id == identifier else None))
        write(registry, record)
    done = all(worker.get('terminal') for worker in record['workers'])
    needs_review = any(worker.get('status') in ('requires_review', 'preload_gpu_rejected',
        'uncertain_create_requires_reconciliation') for worker in record['workers'])
    status = ('auxiliary_workers_terminal_need_review' if done and needs_review else
              'auxiliary_workers_finished' if done else 'following_declared_workers')
    record.update(status=status,
                  submitted=any(worker.get('experiment_id') for worker in record['workers']))
    write(registry, record)
    return dict(status=status, requires_review=needs_review,
        workers=observations, terminal=done, new_conditions_or_cases=False,
        training_or_sampler_changed=False, goal_achieved=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registry', type=Path, required=True)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    report = HERE / 'reports/early_evaluation_monitor.json'
    with (args.registry.parent / 'early_evaluation_monitor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                result = observe(args.registry)
            except Exception as error:
                result = dict(status='observation_or_create_requires_review', error=str(error),
                              terminal=False, automatic_retry=False)
            result.update(utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(),
                          interval_seconds=60)
            write(report, result)
            print(json.dumps(result, ensure_ascii=False), flush=True)
            if args.once or result.get('terminal'):
                return
            time.sleep(60)


if __name__ == '__main__':
    main()
