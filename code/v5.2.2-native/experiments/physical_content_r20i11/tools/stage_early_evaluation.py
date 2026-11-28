"""Prepare four bounded workers for the already declared final400 evaluation."""
import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import yaml

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
GROUPS = {
    'extension20': ['normal20'],
    'off_swap': ['off', 'reasoning_swapped'],
    'mean_context': ['source_mean_values', 'physical_video_context_off'],
    'ffn': ['physical_ffn_off'],
}


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-registry', type=Path, required=True)
    args = parser.parse_args()
    training = json.loads(args.training_registry.read_text())
    target_registry = HERE / 'submissions/latest_early_evaluation.json'
    if target_registry.exists():
        raise FileExistsError('Preserve the previously prepared or submitted evaluation')
    folder = Path(training['yaml']).parent / 'early_evaluation400'
    folder.mkdir()
    (folder / 'empty_context').mkdir()
    worker = folder / 'early_evaluation_worker.py'
    shutil.copy2(HERE / 'tools/early_evaluation_worker.py', worker)
    template = yaml.safe_load(Path(training['yaml']).read_text())
    workers = []
    checks = []
    for group, tasks in GROUPS.items():
        directory = folder / group
        directory.mkdir()
        plan = dict(group=group, tasks=tasks,
            training_registry=str(args.training_registry.resolve()),
            configuration=training['config'], source=training['source'],
            run_dir=training['run_dir'])
        plan_path = directory / 'plan.json'
        write(plan_path, plan)
        job = copy.deepcopy(template)
        job.update(name=f'6h-R20IT11-final400-{group}-original-ada48',
            description='Only original fixed60 extension and the five declared paired16 controls; frozen production source. No new conditions, training, or600. ETA excludes queue.',
            max_restarts=0)
        job['resources']['resource_pool'] = 'ada-48g'
        job['resources']['slots_per_trial'] = 1
        job['entrypoint'] = shlex.join(['bash', str(ROOT / 'tools/runtime_python.sh'),
                                      str(worker), '--plan', str(plan_path)])
        job_path = directory / 'job.yaml'
        job_path.write_text(yaml.safe_dump(job, sort_keys=False, allow_unicode=True))
        check = subprocess.run([sys.executable, str(worker), '--plan', str(plan_path),
                                '--preflight'], cwd=ROOT, capture_output=True,
                               text=True, check=True)
        result = json.loads(check.stdout)
        write(directory / 'preflight.json', result)
        checks.append(result)
        workers.append(dict(group=group, tasks=tasks, plan=str(plan_path),
            yaml=str(job_path), empty_context=str(folder / 'empty_context'),
            resource_pool='ada-48g', slots=1, status='prepared_not_submitted'))
    tasks = [task for values in GROUPS.values() for task in values]
    if len(tasks) != 6 or len(set(tasks)) != 6:
        raise ValueError('Each declared condition and the extension must appear once')
    record = dict(version='R20IT11', user_authorized=True,
        training_registry=str(args.training_registry.resolve()),
        configuration=training['config'], source=training['source'],
        run_dir=training['run_dir'], workers=workers,
        maximum_auxiliary_gpus=4, auxiliary_videos=20 + 5 * 16,
        main_normal_videos=40, total_declared_normal_and_control_videos=140,
        source_or_training_changed=False, original_prompts=True,
        require_successful_48gb_step100_preview=True,
        preview_registry=str(HERE / 'submissions/latest_milestone_preview.json'),
        status='prepared_waiting_for_saved400_and_actual48gb_preview',
        submitted=False, created_utc=datetime.now(timezone.utc).isoformat())
    write(target_registry, record)
    write(HERE / 'reports/early_evaluation_protocol_preflight.json', dict(
        status='passed_frozen_production_protocols', workers=checks,
        weights_loaded=False, new_generation=False,
        full_model_quality_or_metric_gain_proven=False))
    print(json.dumps(dict(registry=str(target_registry), groups=GROUPS,
                          maximum_auxiliary_gpus=4, new_gpu_jobs=0)))


if __name__ == '__main__':
    main()
