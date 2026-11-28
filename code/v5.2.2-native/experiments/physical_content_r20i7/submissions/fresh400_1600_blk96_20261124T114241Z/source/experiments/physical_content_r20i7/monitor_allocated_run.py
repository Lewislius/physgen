"""User-requested short-interval, read-only monitoring of one submitted job.

Run with the normal host Python, never the isolated training environment.
Print only state/progress changes. No automatic cancellation or submission.
"""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import time


def read(path):
    try:
        return json.loads(path.read_text()) if path.is_file() else {}
    except json.JSONDecodeError:
        return {}  # A non-atomic progress file can be observed mid-write.


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record',type=Path,required=True)
    parser.add_argument('--interval',type=int,default=30)
    args=parser.parse_args()
    record=read(args.record)
    eid=record['experiment_id']
    control=Path(record['control'])
    output=control/'monitor.json'
    prior=None
    while True:
        now=datetime.now(timezone.utc).isoformat()
        command=['/home/liuzhirui/.local/bin/det','-m','http://10.130.130.5:4096',
                 'experiment','describe',str(eid),'--json']
        try:
            response=subprocess.run(command,capture_output=True,text=True,timeout=30)
            if response.returncode:
                raise ValueError('Nonzero scheduler response')
            experiment=json.loads(response.stdout[response.stdout.index('['):])[0]['experiment']
        except (ValueError,KeyError,IndexError,subprocess.TimeoutExpired):
            print(json.dumps(dict(experiment_id=eid,observation_error=True,at=now)),flush=True)
            time.sleep(args.interval)
            continue
        runtime=read(control/'pipeline_status.json')
        check=read(control/'full_size_check.json')
        train=read(Path(record['run_dir'])/'status.json')
        evaluation=read(Path(record['run_dir'])/'evaluation/pipeline_status.json')
        state=dict(experiment_id=eid,state=experiment['state'],pool=experiment.get('resourcePool'),
            trials=experiment.get('trialIds'),stage=runtime.get('stage'),gpu=runtime.get('gpu'),
            check_status=check.get('status'),discarded_updates=len(check.get('iterations',[])),
            training_update=train.get('update'),evaluation_stage=evaluation.get('stage'))
        temporary=output.with_suffix('.partial.json')
        temporary.write_text(json.dumps(dict(state,pid=os.getpid(),last_checked_at=now),indent=2)+'\n')
        temporary.replace(output)
        if state!=prior:
            print(json.dumps(dict(state,at=now),ensure_ascii=False),flush=True)
            prior=state
        if experiment['state'] in ('STATE_COMPLETED','STATE_ERROR','STATE_CANCELED','STATE_DELETED'):
            return
        time.sleep(args.interval)


if __name__=='__main__':
    main()
