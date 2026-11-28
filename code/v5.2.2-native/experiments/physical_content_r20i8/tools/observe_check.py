"""Read only this submitted check; print whitelisted state, never cluster config."""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--startup', action='store_true')
    args = parser.parse_args()
    path = HERE/'submissions/latest_check.json'
    record = json.loads(path.read_text())
    now = datetime.now(timezone.utc)
    previous = record.get('last_verified_cluster', {})
    if (previous.get('id') == record['experiment_id'] and
            previous.get('state') in ('STATE_COMPLETED', 'STATE_ERROR', 'STATE_CANCELED', 'STATE_DELETED')):
        print(json.dumps(dict(status='already_terminal_not_repolled',
                              experiment=previous)))
        return
    report_path = Path(record['report'])
    due = datetime.fromisoformat(record['next_routine_check_utc'])
    report_new = report_path.is_file() and 'integration_report' not in record
    if now < due and not args.startup and not report_new:
        print(json.dumps(dict(status='not_due', next_check_utc=due.isoformat(),
                              experiment_id=record['experiment_id'])))
        return
    command = ['/home/liuzhirui/.local/bin/det', '-m', record['master'],
               'experiment', 'describe', str(record['experiment_id']), '--json']
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    response = json.loads(result.stdout)
    experiment = response[0]['experiment']
    public = {key: experiment.get(key) for key in
              ('id', 'state', 'trialIds', 'startTime', 'endTime')}
    record['last_verified_cluster'] = public
    record['last_verified_utc'] = now.isoformat()
    record['next_routine_check_utc'] = (now+timedelta(minutes=30)).isoformat()
    if report_path.is_file():
        report = json.loads(report_path.read_text())
        record['integration_report'] = {key: report.get(key) for key in
            ('status', 'gpu', 'schema', 'actual_optimizer_updates', 'peak_gib',
             'seconds', 'weights_retained', 'formal_training_released')}
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n')
    Path(record['yaml']).with_name('submission.json').write_text(
        json.dumps(record, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(dict(checked_utc=now.isoformat(), experiment=public,
                         report=record.get('integration_report'),
                         next_check_utc=record['next_routine_check_utc'])))


if __name__ == '__main__':
    main()
