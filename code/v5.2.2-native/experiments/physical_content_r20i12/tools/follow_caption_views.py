"""Observe the registered native T5 preparation without creating more tasks."""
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
    report = args.registry.parents[1]/'reports/native_caption_preparation_monitor.json'
    with report.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            record = read(args.registry)
            identifier = record['experiment_id']
            if not identifier or record['native_caption_encodings'] != 760 or record['Qwen_preprocessing']:
                raise ValueError('Observe only the same declared native-caption task')
            try:
                result = subprocess.run(['/home/liuzhirui/.local/bin/det', '-m',
                    'http://10.130.130.5:4096', 'experiment', 'describe', str(identifier), '--json'],
                    capture_output=True, text=True, timeout=40, check=True)
                response = json.loads(result.stdout)
                response = response[0] if isinstance(response, list) else response
                state = response['experiment']['state']
                observation = dict(state=state,
                    terminal=state in {'STATE_COMPLETED', 'STATE_ERROR', 'STATE_CANCELED', 'STATE_DELETED'})
            except Exception as error:
                observation = dict(state='observation_unknown', terminal=False,
                                   observation_error=type(error).__name__)
            folder = Path(record['output'])
            observation.update(experiment_id=identifier, preparation=read(folder/'status.json'),
                ready=read(folder/'ready.json'), automatic_retry=False, pid=os.getpid(),
                interval_seconds=60, utc=datetime.now(timezone.utc).isoformat())
            temporary = report.with_suffix('.tmp')
            temporary.write_text(json.dumps(observation, ensure_ascii=False, indent=2)+'\n')
            temporary.replace(report)
            print(json.dumps(observation, ensure_ascii=False), flush=True)
            if observation['terminal']:
                return
            time.sleep(60)


if __name__ == '__main__':
    main()
