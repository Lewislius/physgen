"""Allow rapid allocation retries, with at most one actual training process."""
import fcntl
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT/'snapshots/20261120T160037Z'
sys.path.insert(0, str(SNAPSHOT))
import bootstrap  # noqa: E402,F401
from physical_content.common import atomic_json, gpu_guard


if __name__ == '__main__':
    job = ROOT/'reports/jobs'/os.environ['DET_EXPERIMENT_ID']
    job.mkdir(parents=True, exist_ok=True)
    device = gpu_guard(job)  # H100 and excluded devices exit before model load.
    with (ROOT/'reports/training_owner.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            atomic_json(dict(status='duplicate_training_owner_exists'), job/'status.json')
            raise SystemExit(0)
        atomic_json(dict(experiment_id=int(os.environ['DET_EXPERIMENT_ID']),
                         gpu=device, source=str(SNAPSHOT)), ROOT/'reports/training_owner.json')
        from run_candidate import main
        main()
