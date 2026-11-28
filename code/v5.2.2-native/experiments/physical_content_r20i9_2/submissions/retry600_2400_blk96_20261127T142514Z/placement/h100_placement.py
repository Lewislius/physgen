"""Hold one assigned H100 briefly while the formal IT9.2 job gets its Blackwell."""
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parents[2]
FORMAL = EXPERIMENT / 'submissions/latest_formal.json'
DET = '/home/liuzhirui/.local/bin/det'
TERMINAL = {'STATE_COMPLETED', 'STATE_CANCELED', 'STATE_ERROR', 'STATE_DELETED'}


def read(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, ValueError):
        return {}


def save(path, record):
    pending = path.with_name(path.name + f'.{os.getpid()}.partial')
    pending.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
    pending.replace(path)


def note(event, **data):
    row = dict(utc=datetime.now(timezone.utc).isoformat(), event=event, **data)
    with (HERE / 'events.jsonl').open('a') as stream:
        stream.write(json.dumps(row) + '\n')
    print(json.dumps(row), flush=True)


def training_has_card(formal):
    marker = read(EXPERIMENT / 'reports/gpu_allocations' / f"{formal.get('experiment_id')}.json")
    return bool(marker and 'BLACKWELL' in marker.get('gpu','').upper()
                and not marker.get('wrong_h100') and not marker.get('excluded_device'))


def inside():
    job = int(os.environ['DET_EXPERIMENT_ID'])
    initial = time.monotonic()
    # Use the scheduler's slot record if the container presents several NVML devices.
    gpu = ''
    try:
        query = subprocess.run(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],
                               capture_output=True, text=True, timeout=8)
        names = query.stdout.strip().splitlines()
        if query.returncode == 0 and len(names) == 1:
            gpu = names[0]
    except (OSError, subprocess.TimeoutExpired):
        pass
    while not gpu and time.monotonic()-initial < 25:
        gpu = read(HERE / f'card-{job}.json').get('device','')
        if not gpu:
            time.sleep(1)
    note('placement_device', job=job, gpu=gpu)
    if 'H100' not in gpu.upper():
        return
    while time.monotonic()-initial < 900:
        if (HERE / f'release-{job}').exists() or training_has_card(read(FORMAL)):
            return
        time.sleep(2)


def det(*args):
    return subprocess.run([DET, *args], capture_output=True, text=True, timeout=30)


def state(job):
    result = det('e','describe',str(job),'--json')
    if result.returncode:
        return None
    entries = json.loads(result.stdout)
    return entries[0]['experiment']['state'] if entries else None


def finish(job):
    if not job:
        return
    (HERE / f'release-{job}').touch()
    if state(job) not in TERMINAL:
        det('e','kill',str(job))
    for _ in range(20):
        result = state(job)
        if result in TERMINAL:
            note('temporary_job_released', job=job, state=result)
            save(HERE/'active.json', {'job':None,'last_released':job,'terminal_state':result})
            return
        time.sleep(2)
    raise RuntimeError(f'Temporary job {job} release requires verification')


def host():
    lock = (HERE/'host.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    formal = read(FORMAL)
    assert Path(formal['yaml']).parent == HERE.parent
    active = read(HERE/'active.json').get('job')
    config = read(Path(formal['yaml']))
    config.update(name='15min-R20IT9.2-temporary-H100-placement',
                  description='User-authorized temporary placement. Releases on Blackwell, on target allocation, or after 15 minutes. No model or data.',
                  entrypoint=f'python3 -B -u {Path(__file__).resolve()} --inside')
    config['environment']['environment_variables'] = ['PYTHONUNBUFFERED=1']
    config['checkpoint_storage']['storage_path'] = str((HERE/'determined').relative_to('/home/liuzhirui'))
    config['bind_mounts'] = [m for m in config['bind_mounts'] if m['container_path']=='/home/liuzhirui']
    save(HERE/'job.yaml',config)
    try:
        while True:
            formal = read(FORMAL)
            if Path(formal['yaml']).parent != HERE.parent:
                return
            if training_has_card(formal):
                note('training_confirmed', job=formal['experiment_id'])
                return
            response = det('slot','list','--json')
            if response.returncode:
                time.sleep(3)
                continue
            slots = [r for r in json.loads(response.stdout) if r['resource_pools']=='blk-96g']
            if active:
                for r in slots:
                    if str(r['allocation_id']).split('.')[0] == str(active):
                        save(HERE/f'card-{active}.json', r)
                result = state(active)
                if result in TERMINAL:
                    note('temporary_job_ended', job=active, state=result)
                    save(HERE/'active.json', {'job':None,'last_released':active,'terminal_state':result})
                    active = None
            if not active and any(r['enabled'] and not r['draining'] and r['allocation_id']=='FREE'
                                  and 'H100' in r['device'].upper() for r in slots):
                created = det('e','create',str(HERE/'job.yaml'),formal['empty_context'])
                match = re.search(r'Created experiment (\d+)',created.stdout)
                if created.returncode or not match:
                    raise RuntimeError('Reconcile temporary creation with master before any additional request')
                active = int(match.group(1))
                save(HERE/'active.json', {'job':active})
                note('temporary_job_submitted', job=active)
            time.sleep(2)
    finally:
        finish(active)


if __name__ == '__main__':
    inside() if sys.argv[1:]==['--inside'] else host()
