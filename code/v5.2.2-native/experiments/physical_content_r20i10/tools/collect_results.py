"""Prepare comparisons from the existing final evaluation, without new GPU jobs.

This host-side collector neither scores videos nor judges their visual quality.
It can publish completed auxiliary case scores without replacing an existing
score. It never changes training, sampling, or experiment allocation.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from summarize_comparison import CONTROLS, NATIVE, ROOT, make_report


# Chosen from previously reviewed failures and positive process examples,
# before any final IT10 scores are available. Scores do not choose these cases.
PROCESS_REVIEW_CASES = {
    'VP001': 'Takeoff, flight and landing; body identity through motion',
    'VP004': 'Applied bending, fracture and persistence of the broken state',
    'VP008': 'Landing, trampoline deformation and subsequent takeoff',
    'VP015': 'Oar entry, water contact and withdrawal',
    'VP016': 'Probe approach, contact and the insect response',
    'VP018': 'Connection to the load and visible dragging',
    'VP020': 'Untied material, tying and the completed bow',
    'VP034': 'Visible inflation over time, with balloon identity retained',
}


def read(path):
    return json.loads(path.read_text())


def write(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.collector.tmp')
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def signature(paths):
    return {str(path): [path.stat().st_mtime_ns, path.stat().st_size]
            for path in paths if path.is_file()}


def publish_auxiliary_scores(evaluation, run):
    """Make completed official scores reusable while the worker continues."""
    source = evaluation / 'early_normal60_scores'
    destination = evaluation / 'videophy60'
    if not (source / 'manifest.json').is_file():
        return dict(status='not_started', published_case_scores=0)
    plan, canonical = read(source / 'manifest.json'), read(destination / 'manifest.json')
    for key in ('checkpoint', 'revision', 'sampling', 'evaluation',
                'generation_prompt_variant', 'mode'):
        if plan[key] != canonical[key]:
            raise ValueError(f'Auxiliary scoring provenance differs: {key}')
    if (Path(plan['checkpoint']).resolve() != run / 'step0400.pt'
            or plan['mode'] != 'normal'
            or plan['generation_prompt_variant'] != 'original'):
        raise ValueError('Publish only final400 original normal scores')
    expected = {case['id']: case for case in canonical['cases']}
    published = []
    for case in plan['cases']:
        identifier = case['id']
        if identifier not in expected or case['caption'] != expected[identifier]['caption']:
            raise ValueError(f'Unexpected auxiliary score case: {identifier}')
        origin_folder = source / 'cases' / identifier
        target_folder = destination / 'cases' / identifier
        # Scores must describe the very same video bytes, including when a
        # concurrent main scorer has already produced its own case result.
        if not (target_folder / 'planned.mp4').samefile(origin_folder / 'planned.mp4'):
            raise ValueError(f'Auxiliary score refers to another video: {identifier}')
        for task in ('sa', 'pc'):
            origin = origin_folder / f'planned.{task}.json'
            try:
                record = read(origin)
            except (FileNotFoundError, json.JSONDecodeError):
                # The scorer writes a small JSON file directly. Wait until
                # the complete record can be read; never copy partial bytes.
                continue
            if (record.get('case_id') != identifier or record.get('task') != task
                    or record.get('score') not in (1, 2, 3, 4, 5)):
                raise ValueError(f'Invalid auxiliary case score: {origin}')
            try:
                os.link(origin, target_folder / origin.name)
                published.append(f'{identifier}/{task}')
            except FileExistsError:
                pass
    return dict(status='publishing_completed_case_scores_only',
                published_case_scores=len(published), published=published,
                existing_scores_replaced=False, partial_summary_published=False)


def collect_process_images(evaluation, folder, normal_ready, *, render):
    """Keep all 81 frames of preselected cases; make no quality judgment."""
    output = folder / 'normal_process81'
    selected = sorted(set(normal_ready) & set(PROCESS_REVIEW_CASES))
    pending = [identifier for identifier in selected
               if not (output / f'{identifier}.png').is_file()]
    if render and pending:
        for start in range(0, len(pending), 2):
            subprocess.run([
                'bash', str(ROOT / 'tools/runtime_python.sh'),
                str(ROOT / 'experiments/physical_content_r20i8/tools/prepare_contact_sheets.py'),
                '--evaluation', str(evaluation / 'videophy40'),
                '--output', str(output), '--ids', *pending[start:start + 2],
                '--frames', *map(str, range(81)), '--columns', '9', '--width', '208',
                '--skip-native', '--generated-label', 'IT10 step400 normal',
            ], cwd=ROOT, check=True, timeout=60)
    prepared = sorted(path.stem for path in output.glob('*.png'))
    write(folder / 'process_review_selection.json', dict(
        selection='Preselected historical failures and positive process examples; not selected by IT10 scores',
        cases=PROCESS_REVIEW_CASES, frames=list(range(81)),
        prepared=prepared, visual_review_performed=False,
        purpose='Inspect action progression, transient deformation and state persistence',
        new_generation_or_scoring_jobs=False))
    return prepared


def collect_control_images(evaluation, run, folder, normal_plan, normal_ready, *, render):
    """Pair existing final videos with the same prompt, noise and sampler."""
    normal = evaluation / 'videophy40'
    normal_cases = {case['id']: case for case in normal_plan['cases']}
    prepared = {}
    labels = {
        'off': 'All physical conditioning off',
        'reasoning_swapped': 'Unrelated complete reasoning',
        'source_mean_values': 'Per-source mean values',
        'physical_attention_off': 'Physical attention conditioning off',
        'physical_features_off': 'Physical FFN conditioning off',
    }
    for mode in CONTROLS:
        control = evaluation / 'controls' / mode
        manifest = control / 'manifest.json'
        output = folder / 'normal_vs_controls' / mode
        if manifest.is_file():
            plan = read(manifest)
            cases = {case['id']: case for case in plan['cases']}
            if (len(cases) != 16 or len(plan['cases']) != 16
                    or not set(cases) <= set(normal_cases)):
                raise ValueError(f'Unexpected paired16 manifest: {manifest}')
            pending = []
            for identifier, case in cases.items():
                video = control / case['output']
                metadata = video.with_suffix('.json')
                if (identifier not in normal_ready or not video.is_file()
                        or not metadata.is_file()):
                    continue
                baseline = normal_cases[identifier]
                generated = read(metadata)
                reference = read((normal / baseline['output']).with_suffix('.json'))
                if (generated['checkpoint_step'] != 400 or generated['mode'] != mode
                        or Path(generated['checkpoint']).resolve() != run / 'step0400.pt'
                        or generated['case'] != identifier
                        or generated['generation_caption'] != case['caption']
                        or case['caption'] != baseline['caption']
                        or Path(case['initial_noise']).resolve()
                        != Path(baseline['initial_noise']).resolve()
                        or any(generated[key] != reference[key]
                               for key in ('sampling', 'seed', 'fps'))):
                    raise ValueError(f'Unmatched final control: {metadata}')
                if not (output / f'{identifier}.png').is_file():
                    pending.append(identifier)
            if render and pending:
                # Bound each CPU-only extraction so a backlog does not hide
                # newly arriving scores or hold the collector for minutes.
                for start in range(0, len(pending), 4):
                    subprocess.run([
                        'bash', str(ROOT / 'tools/runtime_python.sh'),
                        str(ROOT / 'experiments/physical_content_r20i8/tools/prepare_contact_sheets.py'),
                        '--evaluation', str(control), '--output', str(output),
                        '--ids', *pending[start:start + 4], '--skip-native',
                        '--reference', 'IT10 step400 normal', str(normal),
                        '--generated-label', labels[mode], '--width', '416',
                    ], cwd=ROOT, check=True, timeout=60)
        prepared[mode] = sorted(path.stem for path in output.glob('*.png'))
    return prepared


def collect(registry_path, run, state, *, render):
    registry = read(registry_path)
    if Path(registry['run_dir']).resolve() != run:
        raise ValueError('The registered run changed; do not mix different candidates')
    evaluation = run / 'evaluation'
    folder = evaluation / 'review_material'
    auxiliary_publication = publish_auxiliary_scores(evaluation, run)
    sources = [evaluation / f'videophy{n}/scores.json' for n in (40, 60)]
    sources += [evaluation / f'controls/{mode}/scores.json' for mode in CONTROLS]
    score_signature = signature(sources)
    comparison_path = evaluation / 'comparison.json'
    if state.get('score_signature') != score_signature or not comparison_path.is_file():
        write(comparison_path, make_report(evaluation))
        state['score_signature'] = score_signature
    report = read(comparison_path)
    normal = evaluation / 'videophy40'
    manifest = normal / 'manifest.json'
    ready = []
    process_images = []
    control_images = {mode: [] for mode in CONTROLS}
    if manifest.is_file():
        plan = read(manifest)
        expected = {f'VP{i:03d}' for i in range(1, 41)}
        if {case['id'] for case in plan['cases']} != expected:
            raise ValueError('Only the declared final original-prompt fixed40 is collected')
        for case in plan['cases']:
            video = normal / case['output']
            metadata = video.with_suffix('.json')
            if not video.is_file() or not metadata.is_file():
                continue
            generated = read(metadata)
            if (generated['checkpoint_step'] != 400 or generated['mode'] != 'normal'
                    or Path(generated['checkpoint']).resolve() != run / 'step0400.pt'
                    or generated['case'] != case['id']
                    or generated['generation_caption'] != case['caption']):
                raise ValueError(f'Unexpected generation provenance: {metadata}')
            ready.append(case['id'])
        pending = [cid for cid in ready
                   if not (folder / 'native_vs_normal40' / f'{cid}.png').is_file()]
        if render and pending:
            subprocess.run([
                'bash', str(ROOT / 'tools/runtime_python.sh'),
                str(ROOT / 'experiments/physical_content_r20i8/tools/prepare_contact_sheets.py'),
                '--evaluation', str(normal),
                '--output', str(folder / 'native_vs_normal40'),
                '--ids', *pending, '--skip-native',
                '--reference', 'Official Wan2.2 original', str(NATIVE / 'videophy40'),
                '--generated-label', 'IT10 step400 normal', '--width', '416',
            ], cwd=ROOT, check=True, timeout=60)
        control_images = collect_control_images(
            evaluation, run, folder, plan, set(ready), render=render)
        process_images = collect_process_images(
            evaluation, folder, set(ready), render=render)
    complete = all(entry['normal']['status'] == 'complete_scores'
                   for entry in report['suites'].values()) and all(
                       entry['status'] == 'complete_scores' for entry in report['controls'].values())
    state.update(
        utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(),
        registered_experiment=registry.get('experiment_id'),
        run_dir=str(run), comparison=str(comparison_path),
        completed_normal40_videos=sorted(ready),
        prepared_comparison_images=sorted(p.stem for p in
            (folder / 'native_vs_normal40').glob('*.png')),
        prepared_control_comparison_images=control_images,
        prepared_process81_images=process_images,
        auxiliary_score_publication=auxiliary_publication,
        official_score_status={name: entry['normal']['status']
            for name, entry in report['suites'].items()},
        control_score_status={name: entry['status']
            for name, entry in report['controls'].items()},
        status='scores_collected_visual_review_pending' if complete else 'waiting_for_existing_evaluation',
        visual_review_performed=False, quality_goal_met=False, goal_achieved=False,
        new_generation_or_scoring_jobs=False, official_scores_modified=False,
        training_modified=False, last_error=None)
    write(folder / 'collector_status.json', state)
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registry', required=True, type=Path)
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--no-render', action='store_true')
    args = parser.parse_args()
    registry = read(args.registry)
    run = Path(registry['run_dir']).resolve()
    folder = run / 'evaluation/review_material'
    folder.mkdir(parents=True, exist_ok=True)
    state_path = folder / 'collector_status.json'
    state = read(state_path) if state_path.is_file() else {}
    with (folder / 'collector.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                latest = read(args.registry)
                if (Path(latest['run_dir']).resolve() != run
                        or latest.get('stopped_by_user')
                        or latest.get('status') in (
                            'canceled', 'stopped_by_user',
                            'stopped_by_explicit_user_instruction')):
                    state.update(utc=datetime.now(timezone.utc).isoformat(),
                                 status='stopped_following_registered_run',
                                 goal_achieved=False, training_modified=False)
                    write(state_path, state)
                    return
                complete = collect(args.registry, run, state, render=not args.no_render)
                if complete or args.once:
                    return
            except Exception as error:
                state.update(utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(),
                             status='collection_error', last_error=repr(error),
                             goal_achieved=False, training_modified=False)
                write(state_path, state)
                if args.once:
                    raise
                print(repr(error), flush=True)
            # The collector holds no GPU and makes no scheduler calls.
            time.sleep(60)


if __name__ == '__main__':
    main()
