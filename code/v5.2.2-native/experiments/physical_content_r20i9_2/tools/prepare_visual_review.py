"""Prepare chronological comparisons from existing IT9.2 evaluation videos.

No generation or scoring runs here. Extracted sheets remain pending inspection.
The official native reuse must first have passed the actual evaluation entry.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parents[1]
PROJECT = HERE.parents[1]
EXTRACTOR = PROJECT/'experiments/physical_content_r20i8/tools/prepare_contact_sheets.py'


def read(path):
    return json.loads(path.read_text())


def ready_case(folder, case_id):
    manifest = folder/'manifest.json'
    video = folder/'cases'/case_id/'planned.mp4'
    if not all(path.is_file() for path in (manifest, video, video.with_suffix('.json'))):
        return None
    cases = {case['id']: case for case in read(manifest)['cases']}
    return cases.get(case_id)


def prepare(run, case_ids, dense=False):
    cfg = read(run/'config.json')
    evaluation = run/'evaluation'
    marker = evaluation/'native_reference_reuse.json'
    if not marker.is_file():
        return dict(status='waiting_for_verified_evaluation', prepared=[], inspection_performed=False)
    reuse = read(marker)
    native40 = Path(cfg['evaluation']['native_reference_dirs']['original'])
    if (reuse.get('prompt_variant') != 'original'
            or reuse.get('actual_native_inputs_and_scoring_verified') is not True
            or Path(reuse['reference']).resolve() != native40.resolve()):
        raise ValueError('Use the officially verified original-prompt native reference')
    prepared, unavailable = [], []
    for case_id in case_ids:
        generated = next((folder for folder in
            (evaluation/'videophy60', evaluation/'videophy40')
            if ready_case(folder, case_id) is not None), None)
        native = next((folder for folder in
            (native40, native40.parent/'full60/videophy60', native40.parent/'videophy60')
            if ready_case(folder, case_id) is not None), None)
        if generated is None or native is None:
            unavailable.append(case_id)
            continue
        if any(read(folder/'manifest.json').get('fps') != 24
               for folder in (generated, native)):
            raise ValueError('Compare only the fixed40/60 24fps protocol: '+case_id)
        case, reference = ready_case(generated, case_id), ready_case(native, case_id)
        if any(case.get(key) != reference.get(key) for key in
               ('id', 'caption', 'initial_noise', 'geometry', 'generation_seed')):
            raise ValueError('Native comparison has different actual inputs: '+case_id)
        metadata = read(generated/'cases'/case_id/'planned.json')
        if (metadata['mode'] != 'normal' or metadata['prompt_variant'] != 'original'
                or metadata['generation_caption'] != metadata['caption']
                or metadata['caption'] != case['caption']
                or Path(metadata['checkpoint']).resolve() != (run/'step0600.pt').resolve()):
            raise ValueError('Review the original-prompt final normal model: '+case_id)
        target = evaluation/'visual_review'/('dense' if dense else 'comparison')
        output = target/(case_id+'.png')
        if not (output.is_file() and output.with_suffix('.json').is_file()):
            frames = list(range(81)) if dense else [0, 16, 32, 48, 64, 80]
            subprocess.run([sys.executable, '-B', str(EXTRACTOR),
                '--evaluation', str(generated), '--output', str(target), '--ids', case_id,
                '--generated-label', 'IT9.2 final600 original', '--skip-native',
                '--reference', 'Official native original', str(native),
                '--frames', *map(str, frames), '--width', '208' if dense else '416',
                '--columns', '9' if dense else '6'], cwd=PROJECT, check=True)
        prepared.append(dict(case=case_id, sheet=str(output), inspection_performed=False))
    return dict(status='prepared_pending_actual_inspection', prepared=prepared,
                unavailable=unavailable, generated_or_scored=False,
                quality_passed=False, inspection_performed=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--ids', nargs='+', default=[f'VP{i:03d}' for i in range(1, 61)])
    parser.add_argument('--dense', action='store_true')
    args = parser.parse_args()
    if any(case not in {f'VP{i:03d}' for i in range(1, 61)} for case in args.ids):
        parser.error('Use the existing fixed60 case IDs')
    run = args.run_dir or Path(read(HERE/'submissions/latest_formal.json')['run_dir'])
    result = prepare(run, args.ids, args.dense)
    target = run/'evaluation/visual_review/preparation_status.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
