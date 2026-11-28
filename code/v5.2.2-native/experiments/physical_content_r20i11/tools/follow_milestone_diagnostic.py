"""Observe the registered diagnosis; never create or restart a GPU task."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time


def read(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registry', type=Path, required=True)
    args = parser.parse_args()
    report = args.registry.parents[1]/'reports/milestone_diagnostic_monitor.json'
    with report.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            record = read(args.registry)
            if not record.get('experiment_id') or record['cases'] != ['VP004', 'VP008']:
                raise ValueError('Follow the existing declared diagnostic only')
            output = Path(record['output'])
            identifier = record['experiment_id']
            try:
                response = subprocess.run(['/home/liuzhirui/.local/bin/det', '-m',
                    'http://10.130.130.5:4096', 'experiment', 'describe', str(identifier), '--json'],
                    capture_output=True, text=True, timeout=40, check=True)
                data = json.loads(response.stdout)
                data = data[0] if isinstance(data, list) else data
                state = data['experiment']['state']
                result = dict(experiment_id=identifier, state=state,
                    terminal=state in {'STATE_COMPLETED', 'STATE_ERROR', 'STATE_CANCELED', 'STATE_DELETED'})
            except Exception as error:
                result = dict(experiment_id=identifier, state='observation_unknown',
                    observation_error=type(error).__name__, terminal=False)
            result.update(completed_cases=[c for c in record['cases']
                if (output/'cases'/c/'planned.mp4').is_file()
                and (output/'cases'/c/'planned.json').is_file()],
                diagnostic_status=read(output/'diagnostic_status.json'),
                initial_probes_available=(output/'initial_state_probes.json').is_file(),
                model_restored=(output/'manifest.json').is_file(), automatic_restart=False,
                utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), interval_seconds=60)
            temporary = report.with_suffix('.tmp')
            temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
            temporary.replace(report)
            print(json.dumps(result, ensure_ascii=False), flush=True)
            if result['terminal']:
                return
            time.sleep(60)


if __name__ == '__main__':
    main()
