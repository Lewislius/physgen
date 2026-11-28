"""Prepare only completed declared controls against the same normal video.

CPU frame extraction only: no generation, scoring, source edits, or automatic
quality conclusions. A visual inspection must add the actual review notes.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
EXTRACTOR = PROJECT/'analysis/r20it7_results_20261124/prepare_contact_sheets.py'
MODES = ('off','reasoning_swapped','source_mean_values','metaquery_off')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit',type=int,default=4)
    args = parser.parse_args()
    if args.limit < 1:
        raise ValueError('Choose a positive extraction batch')
    registry = json.loads((HERE/'submissions/latest_formal.json').read_text())
    evaluation = Path(registry['run_dir'])/'evaluation'
    normal = evaluation/'videophy40'
    review = HERE/'visual_review/control_review.json'
    reviewed = json.loads(review.read_text()) if review.is_file() else dict(
        experiment_id=registry['experiment_id'],conditions={})
    if reviewed['experiment_id'] != registry['experiment_id']:
        raise ValueError('Do not combine different models into this control review')
    pending = []
    for mode in MODES:
        folder = evaluation/'controls'/mode
        for metadata in sorted(folder.glob('cases/*/planned.json')):
            case = metadata.parent.name
            if case in reviewed['conditions'].get(mode,{}):
                continue
            video = metadata.with_suffix('.mp4')
            if not video.is_file():
                continue
            control = json.loads(metadata.read_text())
            reference = json.loads((normal/'cases'/case/'planned.json').read_text())
            if (control['mode'] != mode or reference['mode'] != 'normal'
                    or any(control[key] != reference[key]
                           for key in ('checkpoint','revision','case','caption','sampling','fps','seed'))
                    or control['checkpoint'] != str(Path(registry['run_dir'])/'step0400.pt')):
                raise ValueError('Normal/control model or declared sampling conditions differ')
            pending.append((mode,case,folder))
    pending = pending[:args.limit]
    for mode,case,folder in pending:
        for name,frames,width,columns,paired in (
            ('controls_paired',(0,16,32,48,64,80),416,6,True),
            ('controls_dense',range(81),208,9,False),
        ):
            target = HERE/'visual_review'/name/mode/f'{case}.png'
            if target.is_file() and target.with_suffix('.json').is_file():
                continue
            command = [sys.executable,'-B',str(EXTRACTOR),'--evaluation',str(folder),
                '--output',str(target.parent),'--ids',case,'--skip-native',
                '--generated-label',f'MQ400 {mode}','--frames',*map(str,frames),
                '--width',str(width),'--columns',str(columns)]
            if paired:
                command += ['--reference','MQ400 normal',str(normal)]
            subprocess.run(command,cwd=PROJECT,check=True)
    print(json.dumps(dict(pending_visual_inspection=[dict(mode=m,case=c) for m,c,_ in pending],
        generated_or_scored=False,review_notes_modified=False)))


if __name__ == '__main__': main()
