"""Prepare matched IT9 normal, native and declared-control review sheets.

Only decode already completed videos. Never generate, score, or mark videos as
reviewed. Reuse the existing contact-sheet implementation and source videos.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parents[1]
PROJECT = HERE.parents[1]
EXTRACTOR = PROJECT / 'experiments/physical_content_r20i8/tools/prepare_contact_sheets.py'
LABELS = {'A_with_law': 'IT9 A with law', 'A_without_law': 'IT9 A without law',
          'B_without_law': 'IT9 B without law', 'native': 'Matched official native'}
CONTROLS = ('off', 'reasoning_swapped', 'source_mean_values',
            'physical_vo_initial', 'physical_iterations_off',
            'physical_association_off')


def read(path):
    return json.loads(path.read_text())


def locations():
    variants = {v['variant']: v for v in read(HERE / 'submissions/two_variants.json')['variants']}
    config = read(Path(variants['A']['config']))
    a = Path(variants['A']['run_dir'])
    b = Path(variants['B']['run_dir'])
    return variants, {'A_with_law': a / 'evaluation',
                      'A_without_law': a / 'evaluation/without_phys_law',
                      'B_without_law': b / 'evaluation',
                      'native': Path(config['evaluation']['native_reference_dir'])}


def completed_case(root, case, native=False):
    folders = [root] if native else [root / 'videophy60', root / 'videophy40']
    for folder in folders:
        video = folder / 'cases' / case / 'planned.mp4'
        metadata = video.with_suffix('.json')
        if video.is_file() and metadata.is_file() and (folder / 'manifest.json').is_file():
            return folder, read(metadata)
    return None


def verify(case, ready, variants):
    reference = next(iter(ready.values()))[1]
    for name, (_, data) in ready.items():
        if data['case'] != case or data['fps'] != 24:
            raise ValueError('Review case/fps differs from the declared protocol')
        if any(data.get(key) != reference.get(key) for key in
               ('caption', 'generation_caption', 'sampling', 'seed', 'fps')):
            raise ValueError('Do not compare videos generated with different actual prompts/noise/protocol')
        if name == 'native':
            if data['mode'] != 'native_reference' or data['phys_law_enabled']:
                raise ValueError('Use the matched official reference, not a physics-off LoRA model')
        else:
            variant = variants[name[0]]
            if (Path(data['checkpoint']).resolve() !=
                    (Path(variant['run_dir']) / 'step0400.pt').resolve()
                    or data['mode'] != 'normal'
                    or data['phys_law_enabled'] != (name == 'A_with_law')):
                raise ValueError('Review video does not belong to the requested final model/law setting')


def extract(folder, case, target, label, references, dense):
    indices = list(range(81)) if dense else [0, 16, 32, 48, 64, 80]
    sources = {name: str(path / 'cases' / case / 'planned.mp4')
               for name, path in references}
    sources[label] = str(folder / 'cases' / case / 'planned.mp4')
    output = target / (case + '.png')
    metadata = output.with_suffix('.json')
    # Rebuild a comparison when a previously missing condition becomes ready;
    # preserve an identical prepared sheet without decoding it again.
    if output.is_file() and metadata.is_file():
        old = read(metadata)
        if old.get('sources') == sources and old.get('frames') == indices:
            return
    command = [sys.executable, '-B', str(EXTRACTOR), '--evaluation', str(folder),
               '--output', str(target), '--ids', case, '--generated-label', label,
               '--skip-native', '--frames', *map(str, indices), '--width',
               '208' if dense else '416', '--columns', '9' if dense else '6']
    for name, directory in references:
        command += ['--reference', name, str(directory)]
    subprocess.run(command, cwd=PROJECT, check=True)


def prepare_controls(args, variants, roots, cases, output):
    name = args.variant
    control_root = roots[name] / 'controls' / args.control
    target = output / 'controls' / name / args.control
    prepared = {}
    for case in cases:
        normal = completed_case(roots[name], case)
        controlled = completed_case(control_root, case, native=True)
        if normal is None or controlled is None:
            continue
        verify(case, {name: normal}, variants)
        data, reference = controlled[1], normal[1]
        if data['case'] != case or data['mode'] != args.control:
            raise ValueError('Control metadata does not match the requested intervention')
        if any(data.get(key) != reference.get(key) for key in
               ('caption', 'generation_caption', 'generation_inputs',
                'sampling', 'seed', 'fps', 'checkpoint', 'revision')):
            raise ValueError('A paired control must use the same model, actual caption and noise')
        # An entirely disabled physical branch may be reused between A's
        # law-on/off contexts. Its recorded original law flag is retained.
        if (data['phys_law_enabled'] != reference['phys_law_enabled']
                and args.control != 'off'):
            raise ValueError('Do not compare different physical-knowledge settings')
        if args.control == 'reasoning_swapped':
            if not data.get('donor') or data['donor'] == case:
                raise ValueError('A reasoning swap needs a distinct recorded donor')
        elif data.get('donor') is not None:
            raise ValueError('Only the reasoning-swap control may change its donor')
        prepared[case] = dict(inspection_performed=False)
        if args.list:
            continue
        references = [(LABELS[name] + ' normal', normal[0])]
        extract(controlled[0], case, target / 'comparison',
                LABELS[name] + ' ' + args.control, references, dense=False)
        if args.dense:
            extract(controlled[0], case, target / 'dense',
                    LABELS[name] + ' ' + args.control, references, dense=True)
    print(json.dumps(dict(variant=name, control=args.control, ready_controls=prepared,
                         generated_or_scored=False, notes_modified=False,
                         extraction_requested=not args.list), ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ids', nargs='+', help='Defaults to all fixed60 case IDs')
    parser.add_argument('--list', action='store_true', help='List available finished videos only')
    parser.add_argument('--dense', action='store_true', help='Also prepare all81 chronological frames per model')
    parser.add_argument('--control', choices=CONTROLS,
                        help='Compare an already generated declared control with its own normal')
    parser.add_argument('--variant', choices=('A_with_law', 'A_without_law', 'B_without_law'),
                        help='Required with --control; selects the same checkpoint/law context')
    args = parser.parse_args()
    if args.control is not None and (args.variant is None or not args.ids):
        parser.error('--control requires --variant and explicit --ids')
    if args.variant is not None and args.control is None:
        parser.error('--variant is used only with --control')
    variants, roots = locations()
    cases = args.ids or [f'VP{i:03d}' for i in range(1, 61)]
    if any(case not in {f'VP{i:03d}' for i in range(1, 61)} for case in cases):
        raise ValueError('Use existing fixed60 case IDs')
    output = HERE / 'reports/visual_review'
    if args.control is not None:
        prepare_controls(args, variants, roots, cases, output)
        return
    prepared = {}
    for case in cases:
        ready = {name: value for name, root in roots.items()
                 if (value := completed_case(root, case, name == 'native')) is not None}
        if not ready:
            continue
        verify(case, ready, variants)
        prepared[case] = {'available': list(ready),
                          'missing': [name for name in roots if name not in ready],
                          'inspection_performed': False}
        if args.list:
            continue
        learned = [name for name in ready if name != 'native']
        if learned:
            selected = learned[0]
            references = [(LABELS[name], ready[name][0])
                          for name in ('native', 'B_without_law', 'A_without_law', 'A_with_law')
                          if name in ready and name != selected]
            extract(ready[selected][0], case, output / 'comparison',
                    LABELS[selected], references, dense=False)
        if args.dense:
            # Review the matched official reference at the same81-frame
            # coverage as learned models; this only decodes existing videos.
            for name in ready:
                extract(ready[name][0], case, output / 'dense' / name,
                        LABELS[name], [], dense=True)
    print(json.dumps(dict(ready_cases=prepared, generated_or_scored=False,
                          notes_modified=False, extraction_requested=not args.list),
                     ensure_ascii=False))


if __name__ == '__main__':
    main()
