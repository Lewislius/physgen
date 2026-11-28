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
RECORD = HERE / 'latest_submission.json'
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
    for path in (RECORD, Path(record['config']).parent / 'submission.json'):
        temporary = path.with_suffix('.tmp.json')
        temporary.write_text(json.dumps(record, indent=2))
        temporary.replace(path)


def command(arguments, timeout=60):
    return subprocess.run(DET + arguments, cwd=BASE, capture_output=True,
                          text=True, timeout=timeout, check=True).stdout


record = json.loads(RECORD.read_text())
last = None
accepted_reported = None
last_progress = None
while True:
    if (HERE / 'STOP_REQUESTED.json').exists():
        report(event='stopped_by_user_marker')
        break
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
            if accepted_reported != experiment_id:
                report(event='accepted_rtx6000', experiment_id=experiment_id,
                       trial_id=record.get('trial_id'), hardware=hardware)
                accepted_reported = experiment_id
            # Recovery is verified only after completing the previously
            # interrupted PV0002, rather than stopping at model startup.
            second = Path(record['output']) / 'cases/PV0002/planned.mp4'
            if second.exists() and second.with_suffix('.json').exists():
                metadata = json.loads(second.with_suffix('.json').read_text())
                if metadata['checkpoint'] != record['checkpoint']:
                    report(event='unexpected_video_provenance_stop', experiment_id=experiment_id)
                    break
                record.update(monitor_status='recovery_verified_past_previous_failure',
                              generation_verified=True, last_startup_status='PV0002 completed')
                save(record)
                report(event='recovery_verified_past_previous_failure', experiment_id=experiment_id,
                       checkpoint=record['checkpoint'], completed_case='PV0002')
                break
            log = job / 'generation.log'
            tail = log.read_text(errors='replace')[-12000:] if log.exists() else ''
            steps = re.findall(r'"case": "PV0002", "step": (\d+)', tail)
            step = int(steps[-1]) if steps else 0
            progress = (experiment_id, step)
            record.update(monitor_status='verifying_resume_on_healthy_rtx', resume_case='PV0002', resume_step=step)
            save(record)
            if progress != last_progress:
                report(event='resume_progress', experiment_id=experiment_id, case='PV0002', step=step)
                last_progress = progress
            time.sleep(10)
            continue
        if state in ('STATE_ERROR', 'STATE_CANCELED', 'STATE_COMPLETED'):
            log = job / 'generation.log'
            tail = log.read_text(errors='replace')[-16000:] if log.exists() else ''
            rejected = ((hardware and hardware.get('accepted') is False and
                         ('H100' in hardware.get('name', '') or
                          hardware.get('rejection_reason') == 'excluded_unstable_gpu')) or
                        ('requires one actual RTX6000' in tail and 'received NVIDIA H100' in tail))
            if state != 'STATE_ERROR' or not rejected:
                report(event='stopped_for_non_hardware_result', experiment_id=experiment_id,
                       state=state, generation_tail=tail[-2200:])
                break
            history = record.setdefault('previous_experiments', [])
            if not any(item['id'] == experiment_id for item in history):
                history.append(dict(id=experiment_id, trial=record.get('trial_id'), state=state,
                                    reason=hardware.get('rejection_reason', 'H100 rejected before model load')
                                    if hardware else 'H100 rejected before model load'))
            save(record)
            # Scheduling hints avoid resubmitting into the same two known
            # unusable slots while every healthy RTX is occupied. The UUID
            # guard inside the job remains authoritative after allocation.
            avoided = record.get('avoid_scheduler_slots', {})
            if avoided:
                slots = json.loads(command(['slot', 'list', '--json']))
                available = [slot for slot in slots
                             if slot.get('resource_pools') == 'blk-96g'
                             and 'RTX' in slot.get('device', '') and '6000' in slot.get('device', '')
                             and slot.get('enabled') and not slot.get('draining')
                             and slot.get('allocation_id') == 'FREE'
                             and str(slot.get('slot_id')) not in avoided.get(slot.get('agent_id'), [])]
                if not available:
                    record['monitor_status'] = 'waiting_for_healthy_rtx_slot'
                    record['last_checked'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
                    save(record)
                    report(event='waiting_for_healthy_rtx_slot', last_experiment=experiment_id)
                    time.sleep(30)
                    continue
            record['monitor_status'] = 'resubmitting'
            try:
                created = command(['experiment', 'create', record['config'],
                                   record['empty_context']])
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
