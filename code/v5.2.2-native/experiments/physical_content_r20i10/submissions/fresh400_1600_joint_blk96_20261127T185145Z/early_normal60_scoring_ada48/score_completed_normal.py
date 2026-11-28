"""Score already generated normal40/60 videos, without adding generation.

The immutable main evaluation continues generating. This bounded worker takes
one snapshot of completed cases, scores linked videos with the same official
evaluator, and publishes only case score files. It never publishes a partial
summary as a final result or changes the main manifest.
"""
import argparse
from datetime import datetime, timezone
import json
import os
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


def completed_cases(canonical, manifest):
    completed = []
    for case in manifest['cases']:
        folder = canonical / 'cases' / case['id']
        video, metadata = folder / 'planned.mp4', folder / 'planned.json'
        if not video.is_file() or not metadata.is_file():
            continue
        saved = read(metadata)
        expected = dict(checkpoint=manifest['checkpoint'], checkpoint_step=400,
                        revision=manifest['revision'], case=case['id'],
                        caption=case['caption'], generation_caption=case['caption'],
                        mode='normal', sampling=manifest['sampling'],
                        fps=24, prompt_variant='original', donor=None)
        if any(saved.get(k) != v for k, v in expected.items()):
            raise ValueError('An existing video differs from final400 original normal: ' + case['id'])
        completed.append(case)
    return completed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    plan = read(args.plan)
    registry = read(plan['training_registry'])
    run, source = Path(plan['run_dir']), Path(plan['source'])
    if (registry['run_dir'] != str(run) or registry['source'] != str(source)
            or not registry.get('user_authorized') or registry.get('stopped_by_user')):
        raise RuntimeError('The authorized final evaluation changed or stopped')
    suite = plan.get('suite', 'videophy40')
    if suite not in ('videophy40', 'videophy60'):
        raise ValueError('Only the existing original40/60 evaluations are authorized')
    canonical = run / 'evaluation' / suite
    manifest = read(canonical / 'manifest.json')
    if (manifest['checkpoint'] != str(run / 'step0400.pt')
            or manifest['checkpoint_step'] != 400 or manifest['mode'] != 'normal'
            or manifest['generation_prompt_variant'] != 'original'
            or len(manifest['cases']) != {'videophy40': 40, 'videophy60': 60}[suite]):
        raise ValueError('Only the existing final400 original40/60 is authorized')
    cases = completed_cases(canonical, manifest)
    if plan.get('pending_only', False):
        cases = [case for case in cases if any(not (
            canonical / 'cases' / case['id'] / f'planned.{task}.json').is_file()
            for task in ('sa', 'pc'))]
    if not cases:
        raise ValueError('No existing completed videos to score')
    if args.preflight:
        print(json.dumps(dict(status='passed_existing_video_metadata', count=len(cases),
            cases=[c['id'] for c in cases], new_videos=0, training_changed=False)))
        return
    sys.path.insert(0, str(source))
    import torch
    from experiments.physical_content_r20i7.evaluate_run import scoring_environment
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Use one allocated48GB evaluation GPU')
    gpu = torch.cuda.get_device_properties(0)
    if gpu.total_memory / 2**30 < 44 or 'H100' in gpu.name.upper():
        raise RuntimeError('Expected one48GB evaluation GPU')
    staging_name = plan.get('staging_subdir', 'early_normal_scores')
    if staging_name not in ('early_normal_scores', 'early_normal60_scores'):
        raise ValueError('Use a separate bounded scoring directory')
    staging = run / 'evaluation' / staging_name
    snapshot = dict(manifest, cases=cases)
    if (staging / 'manifest.json').exists():
        raise FileExistsError('Preserve the previous bounded scoring snapshot')
    for case in cases:
        target = staging / 'cases' / case['id']
        target.mkdir(parents=True, exist_ok=True)
        for suffix in ('mp4', 'json'):
            os.link(canonical / 'cases' / case['id'] / ('planned.' + suffix),
                    target / ('planned.' + suffix))
        for task in ('sa', 'pc'):
            previous = canonical / 'cases' / case['id'] / f'planned.{task}.json'
            if previous.is_file():
                os.link(previous, target / previous.name)
    write(staging / 'manifest.json', snapshot)
    status = staging / 'status.json'
    detail = dict(count=len(cases), cases=[c['id'] for c in cases], new_videos=0,
                  actual_gpu=gpu.name, actual_gpu_uuid=str(gpu.uuid),
                  official_evaluator_changed=False, training_changed=False,
                  suite=suite, final40_result=False, final_result=False,
                  goal_achieved=False)
    write(status, dict(detail, status='scoring', utc=datetime.now(timezone.utc).isoformat()))
    interpreter, environment = scoring_environment()
    subprocess.run([interpreter, '-I', '-B', '-u',
        str(Path(plan['project_root']) / 'tools/evaluate_videophy2.py'), str(staging)],
        cwd=source, env=environment, check=True)
    result = read(staging / 'scores.json')
    if {c['id'] for c in result['cases']} != {c['id'] for c in cases}:
        raise ValueError('The bounded scoring result has missing or extra cases')
    published = 0
    for case in cases:
        for task in ('sa', 'pc'):
            origin = staging / 'cases' / case['id'] / f'planned.{task}.json'
            destination = canonical / 'cases' / case['id'] / origin.name
            try:
                os.link(origin, destination)
                published += 1
            except FileExistsError:
                # The main scorer may have reached this case. Preserve its
                # result; never replace an independently completed score.
                pass
    write(status, dict(detail, status='completed', published_case_score_files=published,
                       utc=datetime.now(timezone.utc).isoformat()))


if __name__ == '__main__':
    main()
