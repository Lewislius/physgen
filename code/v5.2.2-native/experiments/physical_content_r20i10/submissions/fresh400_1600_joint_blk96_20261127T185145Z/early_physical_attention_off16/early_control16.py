"""Complete an already declared paired16 control while normal40 is generating.

Generation uses the immutable production sampler and final400 checkpoint.
Publish a complete directory only; never share a partially generated control
with the original evaluation process. No additional cases or conditions.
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


def publish(staging, destination):
    """Keep an independently started canonical control intact."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return False
    try:
        staging.rename(destination)
    except FileExistsError:
        return False
    except OSError:
        if destination.exists():
            return False
        raise
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    plan = read(args.plan)
    mode = plan['mode']
    registry = read(plan['training_registry'])
    run, source = Path(plan['run_dir']), Path(plan['source'])
    checkpoint = run / 'step0400.pt'
    if (registry['run_dir'] != str(run) or registry['source'] != str(source)
            or not registry.get('user_authorized') or registry.get('stopped_by_user')
            or registry.get('status') in ('canceled', 'stopped_by_user',
                                         'stopped_by_explicit_user_instruction')):
        raise RuntimeError('The authorized training run changed or was stopped')
    sys.path.insert(0, str(source))
    import torch
    from experiments.physical_content_r20i10 import infer
    from experiments.physical_content_r20i10.evaluation_inputs import PAIRED, protocol, make_plan
    from experiments.physical_content_r20i7.evaluate_run import scoring_environment
    if not Path(infer.__file__).resolve().is_relative_to(source):
        raise RuntimeError('Inference must come from the immutable training snapshot')
    record = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    cfg = infer.checkpoint_config(record)
    del record
    if mode not in cfg['evaluation']['controls'] or tuple(plan['cases']) != PAIRED:
        raise ValueError('Use only an already declared paired16 condition and cases')
    reference, cases = protocol('videophy40', list(PAIRED))
    expected = make_plan(cfg, reference, cases, checkpoint, 'videophy40', mode,
                         checkpoint_step=400)
    staging = run / 'evaluation/early_paired16' / mode
    destination = run / 'evaluation/controls' / mode
    status = run / 'evaluation/early_paired16' / f'{mode}_status.json'
    if args.preflight:
        print(json.dumps(dict(checkpoint=str(checkpoint), count=len(cases), mode=mode,
            source=str(source), original_prompts=True, expected_manifest=expected,
            generation_started=False), ensure_ascii=False))
        return
    if destination.exists():
        write(status, dict(status='canonical_control_already_started',
                           additional_generation=False, utc=datetime.now(timezone.utc).isoformat()))
        return
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Use one allocated48GB evaluation GPU')
    gpu = torch.cuda.get_device_properties(0)
    if gpu.total_memory / 2**30 < 44 or 'H100' in gpu.name.upper():
        raise RuntimeError('Expected one48GB evaluation GPU')
    detail = dict(checkpoint=str(checkpoint), mode=mode, cases=list(PAIRED),
                  actual_gpu=gpu.name, actual_gpu_uuid=str(gpu.uuid),
                  source=str(source), training_changed=False,
                  new_conditions_or_cases=False, goal_achieved=False)
    write(status, dict(detail, status='generating', utc=datetime.now(timezone.utc).isoformat()))
    subprocess.run([sys.executable, '-B', '-u', str(Path(infer.__file__)),
        '--checkpoint', str(checkpoint), '--output', str(staging),
        '--suite', 'videophy40', '--mode', mode, '--cases', *PAIRED],
        cwd=source, check=True)
    if read(staging / 'manifest.json') != expected:
        raise ValueError('Generated control differs from the canonical protocol')
    write(status, dict(detail, status='scoring', utc=datetime.now(timezone.utc).isoformat()))
    score_python, score_env = scoring_environment()
    # The old evaluate.py generation guard is Blackwell-only. Use its exact
    # official scorer directly on the allocated48GB card, then its summarizer.
    subprocess.run([score_python, '-I', '-B', '-u',
        str(Path(plan['project_root']) / 'tools/evaluate_videophy2.py'), str(staging)],
        env=score_env, cwd=source, check=True)
    subprocess.run([score_python, '-I', '-B', '-u',
        str(source / 'experiments/physical_content_r20i7/evaluate.py'), str(staging),
        '--summarize-only'], env=score_env, cwd=source, check=True)
    scores = read(staging / 'scores.json')
    if {case['id'] for case in scores['cases']} != set(PAIRED) or len(scores['cases']) != 16:
        raise ValueError('Incomplete control scores cannot be published')
    published = publish(staging, destination)
    write(status, dict(detail, status='completed', published_to_canonical=published,
        output=str(destination if published else staging),
        utc=datetime.now(timezone.utc).isoformat()))


if __name__ == '__main__':
    main()
