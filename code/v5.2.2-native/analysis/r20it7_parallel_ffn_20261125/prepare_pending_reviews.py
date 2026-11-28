"""Extract existing completed normal videos for review, never generate or score.

Only a human visual inspection may add an entry to visual_review/review.json.
Preparing images here does not mark a video reviewed or establish quality.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
EXTRACTOR = PROJECT/'analysis/r20it7_results_20261124/prepare_contact_sheets.py'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=4)
    args = parser.parse_args()
    if args.limit < 1:
        raise ValueError('Use a positive number of videos to prepare')
    record = json.loads((HERE/'submissions/latest_formal.json').read_text())
    output = HERE/'visual_review'
    reviewed = json.loads((output/'review.json').read_text())
    if reviewed['experiment_id'] != record['experiment_id']:
        raise ValueError('Do not mix different formal models into one review')
    evaluation = Path(record['run_dir'])/'evaluation'
    suite = ('videophy60' if (evaluation/'videophy60/manifest.json').is_file()
             else 'videophy40')
    evaluation = evaluation/suite
    cases = [p.parent.name for p in sorted(evaluation.glob('cases/*/planned.json'))
             if p.with_suffix('.mp4').is_file() and p.parent.name not in reviewed['cases']]
    cases = cases[:args.limit]
    for case in cases:
        for folder, frames, width, columns, native in (
            ('normal_native', (0, 16, 32, 48, 64, 80), 416, 6, True),
            ('normal_dense', range(81), 208, 9, False),
        ):
            target = output/folder/f'{case}.png'
            if not (target.is_file() and target.with_suffix('.json').is_file()):
                command = [sys.executable, '-B', str(EXTRACTOR),
                    '--evaluation', str(evaluation), '--output', str(target.parent),
                    '--ids', case, '--generated-label', 'IT7-MQ-400',
                    '--frames', *map(str, frames), '--width', str(width),
                    '--columns', str(columns)]
                if not native:
                    command.append('--skip-native')
                subprocess.run(command, cwd=PROJECT, check=True)
    print(json.dumps(dict(suite=suite, pending_visual_inspection=cases,
        generated_or_scored=False, review_notes_modified=False)))


if __name__ == '__main__':
    main()
