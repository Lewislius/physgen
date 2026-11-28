"""Observe the registered user-requested300-step evaluation without restarting it."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import time

from determined.experimental import client
from determined.common.api import bindings


def read(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registry', type=Path, required=True)
    args = parser.parse_args()
    report = args.registry.parents[1]/'reports/milestone300_evaluation_monitor.json'
    session = client.Determined(master='http://10.130.130.5:4096')._session
    with report.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            record = read(args.registry)
            if (record.get('user_authorized') is not True or record.get('checkpoint_step') != 300
                    or record['cases'] != ['VP004', 'VP008', 'VP016', 'VP034']):
                raise ValueError('Observe only the requested same-run300 original4')
            identifier, output = record['experiment_id'], Path(record['output'])
            try:
                experiment = bindings.get_GetExperiment(session, experimentId=identifier).experiment
                state = experiment.state.value
                result = dict(state=state, trial_ids=experiment.trialIds,
                    terminal=state in {'STATE_COMPLETED', 'STATE_ERROR', 'STATE_CANCELED', 'STATE_DELETED'})
            except Exception as error:
                result = dict(state='observation_unknown', observation_error=type(error).__name__, terminal=False)
            result.update(experiment_id=identifier, checkpoint=record['checkpoint'],
                completed_videos=[case for case in record['cases']
                    if (output/'cases'/case/'planned.mp4').is_file()
                    and (output/'cases'/case/'planned.json').is_file()],
                completed_score_pairs=[case for case in record['cases']
                    if all((output/'cases'/case/f'planned.{task}.json').is_file() for task in ('sa', 'pc'))],
                pipeline=read(output/'preview_status.json'), scores=read(output/'scores.json').get('summary'),
                automatic_restart=False, quality_reviewed=False, interval_seconds=60,
                utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid())
            temporary = report.with_suffix('.tmp')
            temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
            temporary.replace(report)
            print(json.dumps(result, ensure_ascii=False), flush=True)
            if result['terminal']:
                return
            time.sleep(60)


if __name__ == '__main__':
    main()
