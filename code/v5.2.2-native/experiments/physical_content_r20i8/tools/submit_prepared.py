"""Submit an authorized prepared task to a real Blackwell without retaining a slot change."""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import subprocess
import time


DET = '/home/liuzhirui/.local/bin/det'
AGENT = 'node9-rtx6000-pro'


def slots(master):
    output = subprocess.run([DET,'-m',master,'slot','list','--json'],
                            capture_output=True,text=True,check=True,timeout=20)
    return [row for row in json.loads(output.stdout) if row.get('agent_id') == AGENT]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared',type=Path,required=True)
    parser.add_argument('--allow-idle-h100-drain',action='store_true')
    args = parser.parse_args()
    record = json.loads(args.prepared.read_text())
    if record.get('experiment_id') is not None:
        raise ValueError('Observe the existing task instead of submitting a duplicate')
    if record.get('submission_attempted_utc') is not None:
        raise ValueError('A create response was not verified; inspect the existing task before retry')
    if record.get('kind') == 'formal_training_plan':
        cfg = json.loads(Path(record['config']).read_text())
        report = json.loads(Path(record['required_full_size_report']).read_text())
        if (cfg.get('submission_hold',True) or cfg.get('status') != 'ready_for_training'
                or report.get('schema') != cfg['version']
                or report.get('status') != 'full_source_private_FFN_integration_passed'):
            raise ValueError('Formal training requires the released configuration and matching full-size check')
    master = record['master']
    current = slots(master)
    available = [row for row in current if row.get('enabled') and not row.get('draining')
                 and row.get('allocation_id') == 'FREE'
                 and 'Blackwell' in row.get('device','')]
    if not available:
        raise RuntimeError('No free Blackwell observed; no task or cluster change made')
    h100 = next((row for row in current if row.get('slot_id') == '0'
                 and 'H100' in row.get('device','')),None)
    exclude = bool(h100 and h100.get('enabled') and not h100.get('draining')
                   and h100.get('allocation_id') == 'FREE')
    if exclude and not args.allow_idle_h100_drain:
        raise RuntimeError('Idle H100 would be chosen; its temporary exclusion needs authorization')
    folder = Path(record['yaml']).parent
    lease = dict(temporary_H100_exclusion_attempted=False,H100_restored=True)
    session = None
    try:
        if exclude:
            from determined.experimental import client
            from determined.common.api import bindings
            session = client.Determined(master=master)._session
            lease.update(temporary_H100_exclusion_attempted=True,H100_restored=False)
            (folder/'hardware_selection.json').write_text(json.dumps(lease,indent=2)+'\n')
            # A task racing the FREE observation may finish; never terminate it.
            bindings.post_DisableSlot(session,agentId=AGENT,slotId='0',
                                      body=bindings.v1DisableSlotRequest(drain=True))
        record['submission_attempted_utc'] = datetime.now(timezone.utc).isoformat()
        record['status'] = 'create_response_unverified'
        args.prepared.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
        (folder/'submission.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
        response = subprocess.run([DET,'-m',master,'experiment','create',
            record['yaml'],record['empty_context']],capture_output=True,text=True,timeout=40)
        (folder/'submit_response.txt').write_text(response.stdout+response.stderr)
        if response.returncode:
            raise RuntimeError('Create failed; inspect the preserved response before retry')
        match = re.search(r'Created experiment\s+(\d+)',response.stdout)
        if not match:
            raise RuntimeError('Unknown create result; inspect existing task before any retry')
        now = datetime.now(timezone.utc)
        record.update(experiment_id=int(match.group(1)),status='submitted_actual_GPU_pending',
            submitted_utc=now.isoformat(),next_routine_check_utc=(now+timedelta(minutes=30)).isoformat(),
            user_authorization='Explicit submit/continue through IT10 after the proposed temporary exclusion.')
        if record.get('kind') == 'formal_training_plan':
            record['formal_training_submitted'] = True
        args.prepared.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
        (folder/'submission.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
        # Restore as soon as this task has been assigned, before model loading.
        # This is bounded allocation observation, not a training polling loop.
        for _ in range(10):
            assigned = [row for row in slots(master)
                        if str(row.get('allocation_id','')).startswith(str(record['experiment_id'])+'.')]
            if assigned:
                lease['assigned_devices'] = [{k:row.get(k) for k in
                    ('agent_id','slot_id','device')} for row in assigned]
                break
            time.sleep(1)
    finally:
        if session is not None and lease['temporary_H100_exclusion_attempted']:
            from determined.common.api import bindings
            bindings.post_EnableSlot(session,agentId=AGENT,slotId='0')
            lease['H100_restored'] = True
        lease['finished_utc'] = datetime.now(timezone.utc).isoformat()
        (folder/'hardware_selection.json').write_text(json.dumps(lease,ensure_ascii=False,indent=2)+'\n')
    if 'assigned_devices' not in lease:
        raise RuntimeError('Task created but allocation remains unverified; observe that ID, do not duplicate')
    record['hardware_selection'] = lease
    args.prepared.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    (folder/'submission.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(experiment_id=record['experiment_id'],status=record['status'],
                         hardware_selection=lease),ensure_ascii=False))


if __name__ == '__main__':
    main()
