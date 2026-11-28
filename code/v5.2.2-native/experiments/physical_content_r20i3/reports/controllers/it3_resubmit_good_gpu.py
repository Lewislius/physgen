#!/usr/bin/env python3
"""Wait for the blk-96g interposer job to release the verified RTX card, then
submit R20IT3 and retry only GPU-policy rejections until it is accepted.

IT4 is deliberately not submitted by this controller: the user asked for IT3
first.  The controller never submits a duplicate while an earlier R20IT3
experiment is QUEUED/RUNNING.  It stops on an accepted allocation or after a
bounded number of rejected allocations.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

DET = '/home/liuzhirui/.local/bin/det'
MASTER = 'http://10.130.130.5:4096'
ROOT = Path('/home/liuzhirui/Project/physGen/code/v5.2.2-native/experiments')
WORKSPACE = ROOT / 'physical_content_r20i3'
YAML = WORKSPACE / 'submissions/r20it3_20261119T104418Z.yaml'
GATE = 70887
GOOD = 'GPU-d46ac459-b58f-cd15-f6b1-e0b8b5156d4b'
TERMINAL = {'STATE_COMPLETED', 'STATE_ERROR', 'STATE_CANCELED'}
ACTIVE = {'STATE_QUEUED', 'STATE_RUNNING', 'STATE_SCHEDULED', 'STATE_RESTARTING'}
POLL = 60
RETRY_DELAY = 120
MAX_ATTEMPTS = 40


def log(message):
    stamp = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    line = f'[{stamp}] {message}'
    print(line, flush=True)
    with (WORKSPACE / 'reports/controllers/it3_resubmit.log').open('a') as stream:
        stream.write(line + '\n')


def det(*args):
    return subprocess.run([DET, '-m', MASTER, *args], capture_output=True,
                          text=True, timeout=180)


def experiment(expid):
    result = det('experiment', 'describe', str(expid), '--json')
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    return json.loads(result.stdout)[0]['experiment']


def state(expid):
    return experiment(expid)['state']


def submit():
    result = det('experiment', 'create', str(YAML), '/home/liuzhirui/EMPTY_CONTEXT')
    text = result.stdout + '\n' + result.stderr
    match = re.search(r'Created experiment (\d+)', text)
    if result.returncode or not match:
        raise RuntimeError(text.strip())
    return int(match.group(1))


def gpu_record(expid):
    path = WORKSPACE / 'reports/jobs' / str(expid) / 'gpu.json'
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def wait_until_gate_releases():
    while True:
        current = state(GATE)
        log(f'gate {GATE} state={current}')
        if current not in ACTIVE:
            return current
        time.sleep(POLL)


def submit_until_accepted():
    for attempt in range(1, MAX_ATTEMPTS + 1):
        expid = submit()
        log(f'attempt {attempt}: submitted experiment {expid}')
        while True:
            current = state(expid)
            record = gpu_record(expid)
            if record is not None:
                accepted = bool(record.get('accepted'))
                log(f'experiment {expid} gpu={record.get("actual")} '
                    f'uuid={record.get("uuid")} accepted={accepted}')
                if accepted and record.get('uuid') == GOOD:
                    return expid
                # A rejected policy trial writes gpu.json and exits; wait for
                # its terminal state before making the next submission.
                while current not in TERMINAL:
                    time.sleep(POLL)
                    current = state(expid)
                log(f'experiment {expid} terminal={current}; retrying')
                break
            if current in TERMINAL:
                log(f'experiment {expid} terminal={current} without accepted gpu record; retrying')
                break
            time.sleep(POLL)
        time.sleep(RETRY_DELAY)
    raise RuntimeError('R20IT3 exceeded the bounded GPU retry budget')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    (WORKSPACE / 'reports/controllers').mkdir(parents=True, exist_ok=True)
    if args.check:
        log(f'check: gate={GATE} state={state(GATE)} yaml={YAML}')
        log(f'check: current workspace={WORKSPACE}')
        return 0
    log('starting R20IT3 good-GPU resubmission controller')
    released = wait_until_gate_releases()
    log(f'gate released with {released}; starting submissions')
    expid = submit_until_accepted()
    record = dict(status='accepted', experiment_id=expid, uuid=GOOD,
                  candidate='R20IT3', yaml=str(YAML), time=time.time())
    (WORKSPACE / 'reports/controllers/it3_resubmit_state.json').write_text(
        json.dumps(record, indent=2) + '\n')
    log(f'SUCCESS experiment {expid} accepted on {GOOD}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
