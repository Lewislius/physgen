"""Restore the previously authorized short slot1 routing exception promptly."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import subprocess
import time

from determined.experimental import client
from determined.common.api import bindings


def slots():
    result = subprocess.run(['/home/liuzhirui/.local/bin/det', '-m',
        'http://10.130.130.5:4096', 'slot', 'list', '--json'],
        capture_output=True, text=True, check=True, timeout=20)
    return json.loads(result.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    if (plan['agent'] != 'node9-rtx6000-pro' or plan['slot'] != '1'
            or plan['original_enabled'] is not True
            or plan['original_draining'] is not False):
        raise ValueError('Restore only the exact previously enabled slot')
    session = client.Determined(master='http://10.130.130.5:4096')._session
    reason = 'bounded_timeout'
    while time.time() < plan['restore_deadline_unix']:
        try:
            record = json.loads(Path(plan['registry']).read_text())
            if record.get('status') in ('canceled', 'stopped_by_user'):
                reason = 'training_canceled'
                break
            identifier = record.get('experiment_id')
            allocated = [s for s in slots() if s['agent_id'] == plan['agent']
                and str(s['slot_id']) == '2'
                and str(s.get('allocation_id', '')).split('.')[0] == str(identifier)]
            if identifier and allocated:
                reason = 'our_candidate_allocated_healthy_slot2'
                break
        except Exception:
            # An observation error never extends the restoration deadline.
            pass
        time.sleep(3)
    with args.plan.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        bindings.post_EnableSlot(session, agentId=plan['agent'], slotId=plan['slot'])
        current = next(s for s in slots() if s['agent_id'] == plan['agent']
                       and str(s['slot_id']) == plan['slot'])
        if not current['enabled'] or current['draining']:
            raise RuntimeError('Original slot state restoration needs review')
        plan.update(status='restored_original_state', reason=reason,
            restored_utc=datetime.now(timezone.utc).isoformat(), actual_slot=current)
        args.plan.write_text(json.dumps(plan, ensure_ascii=False, indent=2)+'\n')
        print(json.dumps(dict(status=plan['status'], reason=reason, slot=plan['slot'])), flush=True)


if __name__ == '__main__':
    main()
