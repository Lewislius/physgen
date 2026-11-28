"""Prepare existing IT8 videos for visual review; never generate or score.

The normal comparison reuses the existing official native and completed MQ
videos. All81 IT8 frames are also extracted. Preparation does not mark any
video reviewed: actual observations belong in the separate review records.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent.parent
PROJECT = HERE.parents[1]
EXTRACTOR = HERE / 'tools/prepare_contact_sheets.py'
MQ_REGISTRY = PROJECT / 'analysis/r20it7_parallel_ffn_20261125/submissions/latest_formal.json'
CONTROLS = ('off', 'reasoning_swapped', 'source_mean_values', 'caption_adapters_off')


def read(path):
    return json.loads(path.read_text())


def reviewed_cases(output, registry, mode):
    path = output / ('review.json' if mode == 'normal' else 'control_review.json')
    if not path.is_file():
        return {}
    record = read(path)
    if record['experiment_id'] != registry['experiment_id']:
        raise ValueError('Do not combine different formal models in one review')
    if mode == 'normal':
        return record['cases']
    return record['conditions'].get(mode, {})


def verify_control(control_path, normal, registry, mode):
    control = read(control_path)
    reference = read(normal / 'cases' / control_path.parent.name / 'planned.json')
    if (control['mode'] != mode or reference['mode'] != 'normal'
            or any(control[key] != reference[key] for key in (
                'checkpoint', 'revision', 'case', 'caption', 'sampling', 'fps', 'seed'))
            or Path(control['checkpoint']).resolve() !=
               (Path(registry['run_dir']) / 'step0400.pt').resolve()):
        raise ValueError('Normal/control model or declared sampling conditions differ')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('normal', *CONTROLS), default='normal')
    parser.add_argument('--limit', type=int, default=4)
    parser.add_argument('--list', action='store_true', help='List ready videos without extracting')
    args = parser.parse_args()
    if args.limit < 1:
        raise ValueError('Use a positive extraction batch')
    registry = read(HERE / 'submissions/latest_formal.json')
    evaluation = Path(registry['run_dir']) / 'evaluation'
    output = HERE / 'reports/visual_review'
    reviewed = reviewed_cases(output, registry, args.mode)
    normal = evaluation / 'videophy40'
    if args.mode == 'normal':
        folder = (evaluation / 'videophy60' if
                  (evaluation / 'videophy60/manifest.json').is_file() else normal)
    else:
        folder = evaluation / 'controls' / args.mode
    pending = []
    for metadata in sorted(folder.glob('cases/*/planned.json')):
        case = metadata.parent.name
        if case in reviewed or not metadata.with_suffix('.mp4').is_file():
            continue
        if args.mode != 'normal':
            verify_control(metadata, normal, registry, args.mode)
        elif Path(read(metadata)['checkpoint']).resolve() != (
                Path(registry['run_dir']) / 'step0400.pt').resolve():
            raise ValueError('Video checkpoint differs from the formal run')
        pending.append(case)
    pending = pending[:args.limit]
    if not args.list:
        mq_record = read(MQ_REGISTRY)
        if mq_record['experiment_id'] != 72115:
            raise ValueError('The declared preceding MQ comparison changed')
        mq = Path(mq_record['run_dir']) / 'evaluation/videophy60'
        for case in pending:
            for dense in (False, True):
                name = 'normal_dense' if dense else 'normal_native_MQ'
                if args.mode != 'normal':
                    name = 'controls_dense' if dense else 'controls_paired'
                target = output / name
                if args.mode != 'normal':
                    target /= args.mode
                image = target / (case + '.png')
                if image.is_file() and image.with_suffix('.json').is_file():
                    continue
                command = [sys.executable, '-B', str(EXTRACTOR), '--evaluation', str(folder),
                    '--output', str(target), '--ids', case, '--generated-label',
                    f'IT8-400 {args.mode}', '--frames',
                    *map(str, range(81) if dense else (0, 16, 32, 48, 64, 80)),
                    '--width', '208' if dense else '416',
                    '--columns', '9' if dense else '6']
                if dense or args.mode != 'normal':
                    command.append('--skip-native')
                if not dense:
                    reference = mq if args.mode == 'normal' else normal
                    label = 'IT7-MQ-400' if args.mode == 'normal' else 'IT8-400 normal'
                    command += ['--reference', label, str(reference)]
                subprocess.run(command, cwd=PROJECT, check=True)
    print(json.dumps(dict(experiment=registry['experiment_id'], mode=args.mode,
        pending_visual_inspection=pending, extraction_requested=not args.list,
        generated_or_scored=False, review_notes_modified=False)))


if __name__ == '__main__':
    main()
