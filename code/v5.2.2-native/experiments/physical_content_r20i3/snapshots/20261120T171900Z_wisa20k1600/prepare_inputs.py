"""Reuse the complete, task-specific frozen input encodings; no new API calls."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bootstrap
import torch
from benchmark_inputs import case_input, reference
from condition_controls import InferenceCache, prepared_i2v_control, validate_control_input
from physical_content.common import FEATURE_ENCODER, atomic_json, load_config


def verify_encoder(cfg, cache, evidence, item, drop):
    folder = cache.root / item['id']
    ready = json.loads((folder / 'ready.json').read_text())
    if 'model' in evidence:
        if (evidence['model'] != FEATURE_ENCODER or
                ready.get('feature_encoder') != cfg['paths']['qwen_checkpoint']):
            raise ValueError(f'Rebuilt evaluation encoder differs for {item["id"]}')
        return
    arm = 'negative' if drop else 'positive'
    suffix = 'null' if drop else 'text'
    source = ready.get('sources', {}).get(arm)
    if source is None:
        source = Path(cfg['paths']['eval_input_encoding_source']) / f'{item["id"]}_{suffix}.pt'
    original = torch.load(source, map_location='cpu', weights_only=True)
    keys = ('words', 'request_words', 'word_groups', 'word_positions')
    if (original.get('model') != FEATURE_ENCODER or original['sample'] != evidence['sample']
            or original['relations'] != evidence['relations']
            or any(not torch.equal(evidence[key], original[key]) for key in keys)):
        raise ValueError(f'Packed evaluation features differ from the Instruct source for {item["id"]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    cache = InferenceCache(cfg['paths']['inference_evidence'], cfg['task'], device='cpu')
    arms, words = 0, 0
    for case in reference()['cases']:
        _, item = case_input(case, cfg['task'])
        for drop in (False, True):
            evidence = cache.input(item, image=item.get('image'), duration=item['duration'], drop=drop)
            if (evidence['native_condition'].shape[0] != evidence['words'].shape[0]
                    or evidence['native_condition'].shape[1] != cfg['model']['width']):
                raise ValueError(f'Physical source-word encodings disagree: {case["id"]}')
            if cfg['task'] == 't2v' and any(k in evidence for k in ('memory', 'scene_memory', 'first_rgb')):
                raise ValueError('Image memory cannot enter T2V')
            if cfg['train'].get('feature_revision'):
                verify_encoder(cfg, cache, evidence, item, drop)
            arms += 1
            words += evidence['words'].shape[0]
    controls = 0
    if cfg['task'] == 'i2v':
        from run_candidate import PAIRED
        cases = {case['id']: case for case in reference()['cases']}
        for case in PAIRED:
            _, item = case_input(cases[case], 'i2v')
            for mode in ('reasoning_swapped', 'empty_reasoning'):
                evidence = prepared_i2v_control(cfg['paths']['control_cache'], case, mode)
                validate_control_input(evidence, item)
                if evidence['native_condition'].shape[0] != evidence['words'].shape[0]:
                    raise ValueError('Control source encoding differs')
                controls += 1
    result = dict(complete=True, task=cfg['task'], arms=arms, words=words,
                  control_arms=controls, api_calls=0, model_forward_calls=0,
                  source=cfg['paths']['inference_evidence'])
    run = Path(cfg['paths']['run_dir'])
    name = run.name if cfg['train'].get('feature_revision') else cfg['plan']
    atomic_json(result, run.parent.parent / 'reports' / f'{name}_inputs.json')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
