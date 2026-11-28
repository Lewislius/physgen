"""Reuse the completed input cache and exact prior ALL600/HARD180 protocol."""
import argparse
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from common import CACHE, REFERENCE, SOURCE, read, save
sys.path.insert(0, str(SOURCE))
import bootstrap
from physical_content.common import load_config


def prepare(cfg):
    previous = read(REFERENCE / 'protocol.json')
    cases = previous['cases']
    if len(cases) != 600 or len({c['id'] for c in cases}) != 600:
        raise ValueError('Expected 600 distinct benchmark case IDs')
    if sum(str(c['is_hard']) == '1' for c in cases) != 180:
        raise ValueError('Expected the existing 180 HARD cases')
    missing = []
    for index, case in enumerate(cases):
        folder = CACHE / case['id']
        for name in ('positive.pt', 'negative.pt', 'conditions.pt', 'noise.pt', 'ready.json'):
            if not (folder / name).is_file():
                missing.append(str(folder / name))
        if not (folder / 'ready.json').is_file():
            continue
        ready = read(folder / 'ready.json')
        if (ready['caption'] != case['caption'] or ready['seed'] != 42 + index
                or ready['scope'] != 'request_only'):
            raise ValueError('Input provenance differs: ' + case['id'])
    if missing:
        raise FileNotFoundError(f'{len(missing)} cache files missing; first: {missing[0]}')
    policy = cfg['inference']
    for field, key in [('steps', 'steps'), ('shift', 'shift'), ('cfg', 'guidance'),
                       ('num_frames', 'frames'), ('width', 'width'), ('height', 'height')]:
        if policy[field] != previous['sampling'][key]:
            raise ValueError('Declared IT5 generation differs from prior benchmark: ' + field)
    run = Path(cfg['paths']['run_dir'])
    workspace = run.parent.parent / 'benchmark600'
    protocol = copy.deepcopy(previous)
    protocol.update(
        workspace=str(workspace), cache=str(CACHE),
        output=str(workspace / 'outputs/r20it5_prophy600'),
        reference_protocol=str(REFERENCE / 'protocol.json'),
        scope=('R20IT5 request-only T2V, own400. Exact prior R20IT2 ALL600/HARD180 '
               'captions, seeds and cached input features; 81 frames, 832x480, '
               'Euler50/shift5/CFG5, playback16fps. Official VideoPhy2 AutoEval, '
               'SA/PC>=4 and their intersection. ProPhy task/prompt/evaluator '
               'comparison; generation backbone/settings are listed explicitly.'))
    protocol['model'] = dict(
        name='r20it5_prophy600', checkpoint=str(run / 'step0400.pt'),
        base_checkpoint=cfg['paths']['wan_checkpoint'], source=str(SOURCE),
        task='t2v', precision='bf16', project_checkpoint='step0400',
        revision=cfg['revision'], prompt_extension=False)
    save(workspace / 'protocol.json', protocol)
    report = dict(cases=600, hard_cases=180, cache_complete=True,
                  source_cache=str(CACHE), new_preprocessing=False,
                  source=str(SOURCE), revision=cfg['revision'],
                  checkpoint=protocol['model']['checkpoint'],
                  checkpoint_present=Path(protocol['model']['checkpoint']).is_file(),
                  generation_invoked_by_preparation=False,
                  playback_fps=16, fixed40_60_playback_fps=24,
                  same_captions_order_seeds_and_hard_subset=True)
    # This is a preparation report, never a generation-progress report.
    save(workspace / 'input_readiness.json', report)
    return protocol, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    _, report = prepare(load_config(args.config))
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
