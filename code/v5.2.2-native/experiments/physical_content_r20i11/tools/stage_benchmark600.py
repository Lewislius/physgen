"""Freeze an unsubmitted future benchmark; never allocate or launch GPUs."""
import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import shutil
import sys

import yaml

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-registry', type=Path, required=True)
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=4)
    parser.add_argument('--pool', choices=('ada-48g', 'amp-48g'), default='ada-48g')
    args = parser.parse_args()
    training = json.loads(args.training_registry.read_text())
    target = HERE/'submissions/latest_benchmark600_preparation.json'
    if target.exists():
        raise FileExistsError('Preserve the existing benchmark preparation')
    checks = json.loads((HERE/'reports/benchmark600_input_checks.json').read_text())
    preflight = json.loads((HERE/'reports/benchmark600_protocol_preflight.json').read_text())
    score_cli = json.loads((HERE/'reports/benchmark600_score_cli_check.json').read_text())
    if (not checks['passed'] or not score_cli['isolated_score_entry_imported']
            or preflight['source'] != training['source']
            or preflight['status'] != 'protocol_ready_pending_final400_and_quality_decision'):
        raise ValueError('Prepare the same checked frozen source')
    folder = Path(training['yaml']).parent/'future_benchmark600'
    folder.mkdir()
    source = folder/'source'
    source.mkdir()
    (folder/'empty_context').mkdir()
    for name in ('common.py', 'run.py', 'README.zh.txt'):
        shutil.copy2(HERE/'benchmark600'/name, source/name)
    checkpoint = Path(training['run_dir'])/'step0400.pt'
    output = Path(training['run_dir'])/'evaluation/prophy600_original'
    command = ['bash', str(ROOT/'tools/runtime_python.sh'), str(source/'run.py'),
        '--stage', 'run', '--source', training['source'], '--checkpoint', str(checkpoint),
        '--output', str(output), '--count', str(args.workers)]
    job = copy.deepcopy(yaml.safe_load(Path(training['yaml']).read_text()))
    job.update(name=f'24h-R20IT11-final400-original600-hard180-{args.pool}-x{args.workers}',
        description='Prepared only. Evaluate the frozen completed IT11 model with original prompts after40/60 and actual quality review. HARD180 is the official subset; no extra180 videos. ETA excludes queue.',
        max_restarts=0, entrypoint=shlex.join(command))
    job['resources'].update(resource_pool=args.pool, slots_per_trial=args.workers)
    job_path = folder/'job.yaml'
    job_path.write_text(yaml.safe_dump(job, sort_keys=False, allow_unicode=True))
    record = dict(version='R20IT11', status='prepared_not_submitted_pending_results',
        submission_hold=True, automatic_submission=False, submitted=False, experiment_id=None,
        quality_or_metric_gain_proven=False, yaml=str(job_path),
        empty_context=str(folder/'empty_context'), entry=str(source/'run.py'),
        source=training['source'], checkpoint=str(checkpoint), output=str(output),
        workers=args.workers, resource_pool=args.pool, original_prompts=True,
        cases=600, hard_subset=180, additional_hard_videos=0, new_gpu_jobs=0,
        decision='Use actual same-normal400 original40/60 and reviewed video quality before deciding whether to submit.',
        created_utc=datetime.now(timezone.utc).isoformat())
    for path in (folder/'preparation.json', target):
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({k:record[k] for k in ('status', 'yaml', 'workers', 'new_gpu_jobs', 'submitted')}))


if __name__ == '__main__':
    main()
