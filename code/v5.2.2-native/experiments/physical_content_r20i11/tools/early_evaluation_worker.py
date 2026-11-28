"""Run only declared final400 cases beside the unchanged main evaluation.

Publish a whole completed directory atomically. The 20-case extension supplies
links to the main40 outputs, never fabricated videos or a partial60 summary.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

CONTROLS = ('off', 'reasoning_swapped', 'source_mean_values',
            'physical_video_context_off', 'physical_ffn_off')
PAIRED = tuple(f'VP{i:03d}' for i in (2, 4, 5, 9, 10, 13, 15, 16,
                                     17, 18, 24, 25, 26, 27, 34, 38))
EXTRA20 = tuple(f'VP{i:03d}' for i in range(41, 61))


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def authorized(plan):
    registry = read(plan['training_registry'])
    return (registry.get('user_authorized') and not registry.get('stopped_by_user')
            and registry.get('status') not in ('canceled', 'stopped_by_user',
                                              'stopped_by_explicit_user_instruction')
            and registry['run_dir'] == plan['run_dir']
            and registry['source'] == plan['source'])


def destination(run, task):
    if task == 'normal20':
        return run / 'evaluation/videophy60'
    if task not in CONTROLS:
        raise ValueError('Only the five existing attribution controls are declared')
    return run / 'evaluation/controls' / task


def present(path):
    return path.exists() or path.is_symlink()


def publish(staging, target):
    """An independently started canonical directory always keeps ownership."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if present(target):
        return False
    try:
        staging.rename(target)
    except OSError:
        if present(target):
            return False
        raise
    return True


def prepare_extension(staging, full_plan, main40):
    partial = read(staging / 'manifest.json')
    scores = read(staging / 'scores.json')
    if ([case['id'] for case in partial['cases']] != list(EXTRA20)
            or {case['id'] for case in scores['cases']} != set(EXTRA20)
            or len(scores['cases']) != 20
            or [case['id'] for case in full_plan['cases']]
            != [f'VP{i:03d}' for i in range(1, 61)]):
        raise ValueError('The extension must contain exactly the declared extra20')
    for key in ('checkpoint', 'revision', 'sampling', 'evaluation', 'mode'):
        if partial[key] != full_plan[key]:
            raise ValueError(f'Extension protocol differs: {key}')
    # Preserve the real20 provenance, but do not expose its scores.json or
    # completed20 status as the canonical completed60 result.
    (staging / 'manifest.json').replace(staging / 'extension20_manifest.json')
    (staging / 'scores.json').replace(staging / 'extension20_scores.json')
    generated = staging / 'generation_status.json'
    if generated.exists():
        generated.replace(staging / 'extension20_generation_status.json')
    for number in range(1, 41):
        identifier = f'VP{number:03d}'
        link = staging / 'cases' / identifier
        reference = (main40 / 'cases' / identifier).resolve()
        if present(link):
            if not link.is_symlink() or link.resolve() != reference:
                raise ValueError('The auxiliary worker cannot generate the main40')
            continue
        link.symlink_to(reference, target_is_directory=True)
    write(staging / 'manifest.json', full_plan)
    write(staging / 'extension20_status.json', dict(
        generated_case_ids=list(EXTRA20), first40_source=str(main40),
        first40_reused=True, full60_summary_written=False,
        selection_by_score_or_quality=False))


def restore_extension_staging(staging, partial_plan, full_plan):
    """Resume safely if a worker stopped during the final directory handoff."""
    archive = staging / 'extension20_manifest.json'
    if not archive.is_file():
        return
    if read(archive) != partial_plan:
        raise ValueError('The preserved20-case protocol differs')
    manifest = staging / 'manifest.json'
    if manifest.exists() and read(manifest) not in (partial_plan, full_plan):
        raise ValueError('Unknown extension staging manifest')
    write(manifest, partial_plan)
    scores = staging / 'scores.json'
    preserved = staging / 'extension20_scores.json'
    if not scores.exists() and preserved.exists():
        write(scores, read(preserved))


def run_command(command, plan, target, *, cwd, environment=None):
    """Stop only this auxiliary child when its work becomes redundant."""
    child = subprocess.Popen(command, cwd=cwd, env=environment)
    try:
        while True:
            try:
                result = child.wait(timeout=15)
                if result:
                    raise subprocess.CalledProcessError(result, command)
                return True
            except subprocess.TimeoutExpired:
                if not authorized(plan) or present(target):
                    child.terminate()
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait(timeout=10)
                    return False
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=10)


def production_api(source):
    sys.path.insert(0, str(source))
    from experiments.physical_content_r20i11 import infer
    from experiments.physical_content_r20i11 import evaluation_inputs as inputs
    from experiments.physical_content_r20i7.evaluate_run import scoring_environment
    if (not Path(infer.__file__).resolve().is_relative_to(source)
            or not Path(inputs.__file__).resolve().is_relative_to(source)
            or tuple(inputs.PAIRED) != PAIRED):
        raise RuntimeError('Use the immutable production source and paired cases')
    return infer, inputs, scoring_environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    plan = read(args.plan)
    run, source = Path(plan['run_dir']), Path(plan['source'])
    cfg = read(plan['configuration'])
    tasks = plan['tasks']
    experiment_id = int(os.environ['DET_EXPERIMENT_ID']) if 'DET_EXPERIMENT_ID' in os.environ else None
    if (not authorized(plan) or not tasks or len(set(tasks)) != len(tasks)
            or not set(tasks) <= set(CONTROLS) | {'normal20'}
            or cfg['evaluation']['controls'] != list(CONTROLS)
            or cfg['version'] != 'R20IT11-cooperative-physical-generation-v2'):
        raise ValueError('The selected run or declared tasks changed')
    checkpoint = run / 'step0400.pt'
    root = run / 'evaluation/early_final400'
    group_status = root / f"{plan['group']}_status.json"
    if not args.preflight and all(present(destination(run, task)) for task in tasks):
        write(group_status, dict(status='canonical_tasks_already_started',
                                experiment_id=experiment_id,
                                new_generation=False, tasks=tasks))
        return
    infer, inputs, scoring_environment = production_api(source)
    plans = {}
    for task in tasks:
        suite, mode, ids = ('videophy60', 'normal', EXTRA20) if task == 'normal20' else (
            'videophy40', task, PAIRED)
        reference, cases = inputs.protocol(suite, list(ids))
        plans[task] = inputs.make_plan(cfg, reference, cases, checkpoint, suite, mode,
                                      checkpoint_step=400)
    if args.preflight:
        print(json.dumps(dict(status='passed_declared_case_and_frozen_protocol',
            tasks={task: [case['id'] for case in value['cases']]
                   for task, value in plans.items()}, checkpoint_exists=checkpoint.is_file(),
            checkpoint_weights_loaded=False, new_generation=False,
            source=str(source)), ensure_ascii=False))
        return
    import torch
    if not checkpoint.is_file() or torch.cuda.device_count() != 1:
        raise RuntimeError('Use the saved final400 and one evaluation GPU')
    gpu = torch.cuda.get_device_properties(0)
    if gpu.total_memory / 2**30 < 44 or 'H100' in gpu.name.upper():
        write(group_status, dict(status='preload_gpu_rejected', gpu=gpu.name,
                                experiment_id=experiment_id,
                                gpu_gib=gpu.total_memory/2**30, model_loaded=False))
        return
    record = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    if infer.checkpoint_config(record) != cfg:
        raise ValueError('The saved400 recipe differs from the selected frozen source')
    del record
    detail = dict(group=plan['group'], checkpoint=str(checkpoint), experiment_id=experiment_id,
                  actual_gpu=gpu.name, actual_gpu_uuid=str(gpu.uuid), tasks=tasks,
                  source=str(source), new_conditions_or_cases=False, goal_achieved=False)
    write(group_status, dict(detail, status='executing_declared_tasks'))
    completed = []
    for task in tasks:
        target = destination(run, task)
        status = root / f'{task}_status.json'
        if not authorized(plan):
            write(group_status, dict(detail, status='training_authorization_stopped'))
            return
        if present(target):
            write(status, dict(detail, status='canonical_task_already_started', task=task))
            continue
        staging = root / task
        expected = plans[task]
        full_plan = None
        if task == 'normal20':
            reference, all_cases = inputs.protocol('videophy60')
            full_plan = inputs.make_plan(cfg, reference, all_cases, checkpoint,
                                         'videophy60', 'normal', checkpoint_step=400)
            restore_extension_staging(staging, expected, full_plan)
        write(status, dict(detail, status='generating', task=task))
        command = [sys.executable, '-B', '-u', str(Path(infer.__file__)),
            '--checkpoint', str(checkpoint), '--output', str(staging),
            '--suite', expected['suite'], '--mode', expected['mode'],
            '--cases', *[case['id'] for case in expected['cases']]]
        if not run_command(command, plan, target, cwd=source):
            write(status, dict(detail, status='auxiliary_generation_stopped', task=task))
            continue
        if read(staging / 'manifest.json') != expected:
            raise ValueError('Generated cases differ from the frozen canonical protocol')
        write(status, dict(detail, status='scoring', task=task))
        interpreter, environment = scoring_environment()
        if not run_command([interpreter, '-I', '-B', '-u',
                str(source / 'experiments/physical_content_r20i11/evaluate.py'), str(staging)],
                plan, target, cwd=source, environment=environment):
            write(status, dict(detail, status='auxiliary_scoring_stopped', task=task))
            continue
        scores = read(staging / 'scores.json')
        if (len(scores['cases']) != len(expected['cases'])
                or {case['id'] for case in scores['cases']}
                != {case['id'] for case in expected['cases']}):
            raise ValueError('Do not publish incomplete or extra case scores')
        if task == 'normal20':
            prepare_extension(staging, full_plan, run / 'evaluation/videophy40')
        published = publish(staging, target)
        write(status, dict(detail, status='completed', task=task,
            published_to_canonical=published, output=str(target if published else staging),
            utc=datetime.now(timezone.utc).isoformat()))
        completed.append(task)
    write(group_status, dict(detail, status='completed', completed_tasks=completed,
        training_modified=False, official_evaluator_modified=False,
        utc=datetime.now(timezone.utc).isoformat()))


if __name__ == '__main__':
    main()
