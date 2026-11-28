"""Honor the user's reduced evaluation scope after the in-flight main40 score."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports'
SCORES = ROOT / 'inference_outputs/r20it5_process400/step0400_seed42/videophy40/scores.json'
SCOPE = REPORTS / 'evaluation_scope.json'
CLI = ['det', '-m', 'http://10.130.130.5:4096', 'experiment']


def save(data):
    temp = SCOPE.with_suffix('.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    temp.replace(SCOPE)


def main():
    scope = dict(reason='User requested removing redundant checks and evaluations after clear IT5 visual regression',
                 keep=['in-flight normal40 generation and scoring', 'AMP71014: six failure cases, four diagnostic controls'],
                 omit=['IT5 additional20/full60', 'IT5 repeated seven controls x16 on RTX'],
                 preserve=['all weights', 'frozen source', 'all existing scores/videos/logs'],
                 state='waiting_for_main40_score', monitor_pid=os.getpid())
    save(scope)
    # Cheap local-file wait only; no periodic model calls or scheduler polling.
    deadline = time.monotonic() + 6*3600
    while time.monotonic() < deadline:
        if SCORES.exists():
            try:
                data = json.loads(SCORES.read_text())
                if data['summary']['count'] == 40 and len(data['cases']) == 40:
                    break
            except (json.JSONDecodeError, KeyError):
                pass
        time.sleep(5)
    else:
        scope['state'] = 'file_wait_timeout; main monitor retains failure handling'
        save(scope); return
    record = json.loads((REPORTS / 'submission_it5.json').read_text())
    experiment = record['experiment_id']
    result = subprocess.run([*CLI, 'describe', str(experiment), '--json'],
                            text=True, capture_output=True, timeout=30, check=True)
    state = json.loads(result.stdout)[0]['experiment']['state']
    scope.update(experiment=experiment, scheduler_before=state, main40_scores=str(SCORES))
    if state not in ('STATE_COMPLETED', 'STATE_CANCELED', 'STATE_DELETED', 'STATE_ERROR'):
        subprocess.run([*CLI, 'cancel', str(experiment)], timeout=30, check=True)
        scope['state'] = 'cancellation_requested_after_complete_main40'
    else:
        scope['state'] = 'main_job_already_terminal'
    save(scope)


if __name__ == '__main__':
    with (REPORTS / 'stop_redundant_after40.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
