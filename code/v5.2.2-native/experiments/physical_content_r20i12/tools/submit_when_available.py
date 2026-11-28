"""Submit the selected IT12 once a suitable Blackwell slot becomes free.

This uses existing training authorization only. It never cancels another job,
changes a slot, or treats an observation failure as available capacity. The
frozen runner still verifies the actual allocated GPU before loading models.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import time

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
DET = '/home/liuzhirui/.local/bin/det'


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def utc():
    return datetime.now(timezone.utc).isoformat()


def cli(*args, timeout=40):
    result = subprocess.run([DET, '-m', os.environ.get('DET_MASTER',
        'http://10.130.130.5:4096'), *map(str, args)],
        capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(result.stderr[-1000:])
    return result.stdout


def free_candidates(slots, policy):
    excluded = {(item['last_agent_id'], str(item['last_slot_id']))
                for item in policy['excluded_gpus']}
    return [slot for slot in slots
        if slot.get('resource_pools') == 'blk-96g'
        and slot.get('enabled') and not slot.get('draining')
        and slot.get('allocation_id') in (None, '', 'FREE')
        and all(word.casefold() in slot.get('device', '').casefold()
                for word in policy['required_name_fragments'])
        and not any(word.casefold() in slot.get('device', '').casefold()
                    for word in policy['reject_name_fragments'])
        and (slot['agent_id'], str(slot['slot_id'])) not in excluded]


def start_monitor(registry):
    name = 'r20it12_monitor'
    exists = subprocess.run(['tmux', 'has-session', '-t', name],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
    if not exists:
        command = shlex.join(['python3', str(HERE / 'tools/follow_training.py'), str(registry)])
        command += ' >> ' + shlex.quote(str(HERE / 'reports/training_monitor.log')) + ' 2>&1'
        subprocess.run(['tmux', 'new-session', '-d', '-s', name,
                        'bash', '-lc', command], check=True)


def start_authorized_h100_placement(record, slots):
    """Use only the explicitly authorized, bounded, no-model H100 helper.

    The helper releases itself as soon as the training GPU guard confirms a
    healthy Blackwell. It never disables slots or touches another user's job.
    """
    if not any(s.get('resource_pools') == 'blk-96g' and s.get('enabled')
               and not s.get('draining') and s.get('allocation_id') in (None, '', 'FREE')
               and 'H100' in s.get('device', '').upper() for s in slots):
        return False
    folder = Path(record['yaml']).parent/'placement'
    name = 'r20it12_placement'
    active = subprocess.run(['tmux', 'has-session', '-t', name],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
    if not active:
        command = shlex.join(['/usr/bin/python3', str(folder/'h100_placement.py')])
        command += ' >> '+shlex.quote(str(folder/'host.log'))+' 2>&1'
        subprocess.run(['tmux', 'new-session', '-d', '-s', name,
                        'bash', '-lc', command], check=True)
    return True


def observe_and_submit(registry):
    record = read(registry)
    if (record.get('version') != 'R20IT12' or not record.get('user_authorized')
            or record.get('stopped_by_user')
            or str(record.get('status', '')).startswith('withdrawn_before_submission')
            or record.get('status') in ('canceled', 'stopped_by_user',
                                        'stopped_by_explicit_user_instruction')):
        return dict(status='stopped_following_authorization', utc=utc()), True
    submission = Path(record['yaml']).parent
    # The interactive agent uses the same lock if an approved resource
    # handoff makes the slot free before this observer's next tick.
    with (submission / 'initial_submission.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        record = read(registry)
        if record.get('experiment_id'):
            start_monitor(registry)
            return dict(status='registered', experiment_id=record['experiment_id'],
                        new_submission=False, utc=utc()), True
        pending = submission / 'initial_submission_pending.json'
        if pending.is_file() and read(pending).get('status') == 'submission_pending':
            return dict(status='uncertain_create_requires_reconciliation',
                        automatic_retry=False, utc=utc()), True
        cfg = read(record['config'])
        checked = read(HERE / 'reports/frozen_source_preflight.json')
        if (cfg['version'] != record['model_schema'] or cfg['status'] != 'ready_for_training'
                or cfg['submission_hold'] or cfg['paths']['run_dir'] != record['run_dir']
                or checked['source'] != record['source']
                or checked['status'] != 'passed_frozen_production_imports_and_config'
                or (cfg['train']['unique_samples'], cfg['train']['gradient_accumulation'],
                    cfg['train']['max_updates'], cfg['train']['save_every']) != (1600, 4, 400, 100)):
            raise ValueError('The selected source/budget has changed')
        ready = Path(cfg['train']['native_caption_views']['plan']).parent/'ready.json'
        if not ready.is_file():
            return dict(status='waiting_for_existing_native_caption_features', utc=utc(),
                training_submitted=False, GPU_reserved=False), False
        completed = read(ready)
        if (completed.get('complete') is not True or completed.get('encoded_caption_views') != 760
                or completed.get('qwen_preprocessing') is not False):
            raise ValueError('The native caption preparation is incomplete')
        inputs_report = submission/'prepared_training_inputs.json'
        if not inputs_report.is_file():
            subprocess.run(['bash', str(ROOT/'tools/runtime_python.sh'), '-B',
                str(HERE/'tools/check_prepared_training_inputs.py'), '--registry', str(registry),
                '--output', str(inputs_report)], cwd=ROOT, check=True, timeout=180)
        inputs = read(inputs_report)
        if (inputs.get('status') != 'passed_actual_prepared_training_inputs'
                or inputs.get('source') != record['source']
                or inputs.get('plan') != cfg['train']['native_caption_views']['plan']):
            raise ValueError('The actual prepared caption/source paths have not been checked')
        slots = json.loads(cli('slot', 'list', '--json'))
        candidates = free_candidates(slots, read(ROOT / 'tools/blk_device_policy.json'))
        if not candidates:
            return dict(status='waiting_for_naturally_free_Blackwell', utc=utc(),
                eligible_free_slots=[], existing_jobs_changed=False, cluster_slots_changed=False), False
        if start_authorized_h100_placement(record, slots):
            return dict(status='waiting_for_authorized_temporary_H100_placement',
                utc=utc(), training_submitted=False, cluster_slots_changed=False), False
        write(pending, dict(status='submission_pending', utc=utc(),
                            source=record['source'], yaml=record['yaml']))
        # Preserve the pending marker on timeout or ambiguous output. Never
        # infer that an observation timeout means experiment creation failed.
        output = cli('experiment', 'create', record['yaml'], record['empty_context'], timeout=120)
        match = re.search(r'Created experiment\s+(\d+)', output, re.IGNORECASE)
        if not match:
            raise RuntimeError('Create output requires reconciliation; do not retry automatically')
        identifier = int(match.group(1))
        record.update(experiment_id=identifier, submitted=True, status='submitted',
            submitted_utc=utc(), state='STATE_QUEUED',
            experiment_url=f'http://10.130.130.5:4096/det/experiments/{identifier}',
            submitted_by='normal_submission_after_observed_free_Blackwell',
            allocation_verified=False, formal_training_started=False)
        write(registry, record)
        write(submission / 'submission.json', record)
        write(pending, dict(status='registered', experiment_id=identifier, utc=utc()))
        start_monitor(registry)
        return dict(status='submitted', experiment_id=identifier, utc=utc(),
            eligible_free_slots=[(s['agent_id'], s['slot_id']) for s in candidates],
            actual_gpu_guard_required=True, existing_jobs_changed=False,
            cluster_slots_changed=False), True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registry', type=Path, required=True)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    status_path = HERE / 'reports/submission_availability.json'
    if args.once:
        # A foreground wakeup can share the per-submission lock with the
        # background observer, without waiting for its whole lifetime.
        status, _ = observe_and_submit(args.registry)
        status.update(pid=os.getpid(), interval_seconds=60)
        write(status_path, status)
        print(json.dumps(status), flush=True)
        return
    with (HERE / 'reports/submission_availability.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        while True:
            try:
                status, done = observe_and_submit(args.registry)
            except Exception as error:
                status, done = dict(status='observation_or_create_requires_review',
                    error=str(error), utc=utc(), capacity_unknown=True), False
            status.update(pid=os.getpid(), interval_seconds=60)
            write(status_path, status)
            print(json.dumps(status), flush=True)
            if done:
                return
            time.sleep(60)


if __name__ == '__main__':
    main()
