"""Identify the allocated GPU through NVML before importing a CUDA runtime."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import time

from blk_devices import assess_device, normalize_uuid


def identify():
    result = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,name',
        '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=15, check=True)
    rows = [dict(index=r[0].strip(), uuid=r[1].strip(), name=r[2].strip())
            for r in csv.reader(result.stdout.splitlines()) if len(r) == 3]
    if len(rows) != 1:
        requested = {normalize_uuid(value) for key in ('NVIDIA_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES')
                     for value in os.environ.get(key, '').split(',') if normalize_uuid(value)}
        rows = [r for r in rows if normalize_uuid(r['uuid']) in requested]
    if len(rows) != 1:
        raise RuntimeError('NVML/visible-device identity is ambiguous; do not guess another GPU')
    return assess_device(rows[0]['name'], rows[0]['uuid'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-dir', type=Path, required=True)
    parser.add_argument('--inspect-interrupted', action='store_true')
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    eid = os.environ['DET_EXPERIMENT_ID']
    record = identify()
    record.update(experiment_id=int(eid), identity_source='NVML_visible_allocation_before_torch')
    path = args.experiment_dir/'reports/gpu_allocations'/f'{eid}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(record), flush=True)
    if args.inspect_interrupted:
        if not record['excluded_device']:
            return
        # Read-only incident evidence. This short allocation also lets the
        # authorized training be scheduled onto a different free card.
        health = subprocess.run(['nvidia-smi', '-i', 'GPU-'+record['gpu_uuid'], '-q'],
            capture_output=True, text=True, timeout=15)
        path.with_suffix('.health.txt').write_text(health.stdout+health.stderr)
        began = time.monotonic()
        while time.monotonic()-began < 180:
            registry = json.loads((args.experiment_dir/'submissions/latest_formal.json').read_text())
            other = args.experiment_dir/'reports/gpu_allocations'/f"{registry.get('experiment_id')}.json"
            if other.is_file() and json.loads(other.read_text()).get('accepted'):
                break
            time.sleep(2)
        return
    if not record['accepted']:
        return
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command:
        raise ValueError('A verified training command is required')
    os.execvp(command[0], command)


if __name__ == '__main__':
    main()
