"""Continue the frozen final evaluation after an authorized resource handoff.

Use the same final400 inference and official evaluator; preserve every existing
video and score. This script does not submit/cancel jobs or alter cluster slots.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    plan = read(args.plan)
    run, source = Path(plan['run_dir']), Path(plan['source'])
    registry = read(plan['training_registry'])
    if registry['run_dir'] != str(run) or registry['source'] != str(source):
        raise ValueError('The frozen model/run changed')
    sys.path.insert(0, str(source))
    import torch
    from experiments.physical_content_r20i10.infer import checkpoint_config
    from experiments.physical_content_r20i10.evaluation_inputs import PAIRED
    from experiments.physical_content_r20i7.evaluate_run import (
        reuse_first40, scoring_environment, paired_scores)
    record = torch.load(run / 'step0400.pt', map_location='cpu', weights_only=True, mmap=True)
    cfg = checkpoint_config(record)
    del record
    evaluation = run / 'evaluation'
    primary = evaluation / 'videophy40/scores.json'
    controls = cfg['evaluation']['controls']
    available = {}
    for mode in controls:
        path = evaluation / f'controls/{mode}/scores.json'
        if path.is_file():
            rows = read(path)['cases']
            if len(rows) != 16 or {row['id'] for row in rows} != set(PAIRED):
                raise ValueError('An existing control is not the declared paired16')
            available[mode] = path
    if args.preflight:
        print(json.dumps(dict(status='frozen_evaluation_handoff_prepared',
            normal40_complete=primary.is_file(), completed_controls=list(available),
            new_conditions=0, new_videos_beyond_original_plan=0,
            checkpoint=str(run / 'step0400.pt'), resource_change_executed=False)))
        return
    handoff = read(plan['approved_handoff'])
    if (handoff.get('authorized') is not True
            or handoff.get('previous_experiment_id') != plan['previous_experiment_id']
            or handoff.get('previous_experiment_terminal') is not True
            or not primary.is_file() or len(available) != len(controls)):
        raise RuntimeError('Finish40/controls and confirm the authorized previous-job termination first')
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Use one allocated48GB evaluation GPU')
    gpu = torch.cuda.get_device_properties(0)
    if gpu.total_memory / 2**30 < 44 or 'H100' in gpu.name.upper():
        raise RuntimeError('Use the planned48GB evaluation GPU')
    status = evaluation / 'continuation48_status.json'
    detail = dict(actual_gpu=gpu.name, actual_gpu_uuid=str(gpu.uuid),
        checkpoint=str(run / 'step0400.pt'), source=str(source),
        previous_experiment_id=plan['previous_experiment_id'],
        sampling_changed=False, extra_cases_or_conditions=False, goal_achieved=False)
    write(status, dict(detail, status='generation60', utc=datetime.now(timezone.utc).isoformat()))
    reuse_first40(evaluation)
    subprocess.run([sys.executable, '-B', '-u',
        str(source / 'experiments/physical_content_r20i10/infer.py'),
        '--checkpoint', str(run / 'step0400.pt'), '--output', str(evaluation / 'videophy60'),
        '--suite', 'videophy60', '--mode', 'normal'], cwd=source, check=True)
    interpreter, environment = scoring_environment()
    write(status, dict(detail, status='scoring60', utc=datetime.now(timezone.utc).isoformat()))
    subprocess.run([interpreter, '-I', '-B', '-u',
        str(Path(plan['project_root']) / 'tools/evaluate_videophy2.py'),
        str(evaluation / 'videophy60')], cwd=source, env=environment, check=True)
    subprocess.run([interpreter, '-I', '-B', '-u',
        str(source / 'experiments/physical_content_r20i7/evaluate.py'),
        str(evaluation / 'videophy60'), '--summarize-only'],
        cwd=source, env=environment, check=True)
    normal = read(primary)['cases']
    controls_rows = {mode: read(path)['cases'] for mode, path in available.items()}
    write(evaluation / 'paired16_scores.json', paired_scores(normal, controls_rows))
    write(evaluation / 'pipeline_status.json', dict(
        status='requested_scores_complete_visual_review_pending', all600=False, goal_achieved=False))
    write(status, dict(detail, status='completed', utc=datetime.now(timezone.utc).isoformat()))


if __name__ == '__main__':
    main()
