"""Read-only monitoring of the two accelerated, already declared controls."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registry', required=True, type=Path)
    parser.add_argument('--report', required=True, type=Path)
    args = parser.parse_args()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            jobs = json.loads(args.registry.read_text())['controls']
            observations = []
            for job in jobs:
                row = dict(experiment_id=job['experiment_id'], mode=job['condition'])
                try:
                    result = subprocess.run(['/home/liuzhirui/.local/bin/det', '-m',
                        'http://10.130.130.5:4096', 'experiment', 'describe',
                        str(job['experiment_id']), '--json'], capture_output=True,
                        text=True, timeout=45, check=True)
                    response = json.loads(result.stdout)
                    response = response[0] if isinstance(response, list) else response
                    row['state'] = response['experiment']['state']
                except (subprocess.SubprocessError, ValueError, KeyError) as error:
                    row.update(state='OBSERVATION_UNAVAILABLE', error=type(error).__name__)
                evaluation = Path(job['run_dir']) / 'evaluation'
                early = evaluation / 'early_paired16'
                status = early / ('status.json' if row['mode'] == 'off'
                                  else f"{row['mode']}_status.json")
                if status.exists():
                    row['progress'] = json.loads(status.read_text())
                folders = [early / row['mode'], evaluation / 'controls' / row['mode']]
                row['completed_case_ids'] = sorted({p.parent.name for folder in folders
                    for p in folder.glob('cases/*/planned.json')
                    if p.with_suffix('.mp4').is_file()})
                row['requires_attention'] = row['state'] in ('STATE_ERROR', 'STATE_CANCELED')
                observations.append(row)
            report = dict(utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(),
                          interval_seconds=180, controls=observations,
                          automatically_submitted=False, training_changed=False)
            temporary = args.report.with_suffix('.tmp')
            temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
            temporary.replace(args.report)
            print(json.dumps({k:v for k,v in report.items() if k != 'controls'}), flush=True)
            if all(row['state'] in ('STATE_COMPLETED', 'STATE_ERROR', 'STATE_CANCELED')
                   for row in observations):
                return
            time.sleep(180)


if __name__ == '__main__':
    main()
