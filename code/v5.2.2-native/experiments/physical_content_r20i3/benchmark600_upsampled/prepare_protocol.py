"""Build the R20IT3-400 protocol from the official VideoPhy2 expanded prompts."""
from collections import Counter
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import unicodedata

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
REFERENCE = WORKSPACE.parent / 'physical_content_r20i2_prophy600'
SOURCE = WORKSPACE / 'snapshots/20261119T104418Z'
CHECKPOINT = WORKSPACE / 'runs/r20it3_centered_value400/step0400.pt'
PROMPT_CSV = ROOT / 'prompt-upsampled-test.csv'
PROMPT_SHA256 = '0b9be9fd8d19d855fdf240ecd169802c59549aa71a147da62a0021841715d49f'
PROMPT_SOURCE = ('https://huggingface.co/datasets/videophysics/videophy2_upsampled_prompts/'
                 'blob/7ad2a47/prompt-upsampled-test.csv')
PAPER = 'https://arxiv.org/html/2512.05564v1#S4.T1'
SPEC_NAME = 'r20it3_step0400_upsampled'
SHARDS = 4

sys.path.insert(0, str(REFERENCE))
from common import read, save


def caption_key(caption):
    return tuple(re.findall(r'\w+', unicodedata.normalize('NFKC', caption).casefold()))


def join_cases(cases):
    if hashlib.sha256(PROMPT_CSV.read_bytes()).hexdigest() != PROMPT_SHA256:
        raise ValueError('Official expanded prompt file digest differs')
    with PROMPT_CSV.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    by_text = {caption_key(row['caption']): row for row in rows}
    if (len(rows) != len(by_text) or len(rows) != 591
            or any(not row['upsampled_caption'].strip() for row in rows)):
        raise ValueError('Unexpected official expanded prompt membership')
    if len(cases) != 600 or len({case['id'] for case in cases}) != 600:
        raise ValueError('The inherited VideoPhy2 case IDs are incomplete')
    if sum(str(case['is_hard']) == '1' for case in cases) != 180:
        raise ValueError('HARD membership differs from the fixed test suite')
    if set(by_text) != {caption_key(case['caption']) for case in cases}:
        raise ValueError('Official short-caption keys differ from the test suite')

    merged = []
    for index, case in enumerate(cases):
        if case['index'] != index:
            raise ValueError('Seed order changed')
        row = by_text[caption_key(case['caption'])]
        merged.append(dict(case, generation_caption=row['upsampled_caption'],
                           official_original_caption=row['caption']))
    return merged


def checkpoint_config():
    import torch

    saved = torch.load(CHECKPOINT, map_location='cpu', mmap=True, weights_only=False)
    cfg = saved['config']
    if (saved['variant_id'], saved['task'], saved['update'], cfg['train']['max_updates']) != (
            'R20IT3', 't2v', 400, 400):
        raise ValueError('Expected the completed R20IT3 T2V step0400 checkpoint')
    if saved['revision'] != cfg['revision'] or saved['physical_source_layers'] != [0, 7, 14, 21, 28]:
        raise ValueError('Checkpoint source revision or physical sites differ')
    if (cfg['input']['external_image'] or cfg['inference']['clamp_first']
            or Path(cfg['paths']['qwen_checkpoint']).name != 'Qwen3-VL-8B-Instruct'):
        raise ValueError('Expected request-only T2V with Instruct features')
    return cfg, saved['design_hash']


def caption_lengths(cases, cfg):
    # Load the official tokenizer module directly to avoid importing the CUDA models.
    path = Path(cfg['paths']['wan_code']) / 'wan/modules/tokenizers.py'
    spec = importlib.util.spec_from_file_location('wan_text_tokenizer', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tokenizer = module.HuggingfaceTokenizer(
        str(Path(cfg['paths']['wan_checkpoint']) / 'google/umt5-xxl'),
        clean='whitespace', local_files_only=True)
    encoded = tokenizer.tokenizer(
        [tokenizer._clean(case['generation_caption']) for case in cases],
        add_special_tokens=True, truncation=False)['input_ids']
    lengths = [len(ids) for ids in encoded]
    if max(lengths) > 512:
        raise ValueError('Official expanded prompt exceeds Wan text capacity')
    return lengths


def main():
    previous = read(REFERENCE / 'protocol.json')
    cfg, design = checkpoint_config()
    cases = join_cases(previous['cases'])
    lengths = caption_lengths(cases, cfg)
    for case, length in zip(cases, lengths, strict=True):
        case['generation_umt5_tokens'] = length
    policy = cfg['inference']
    sampling_keys = {'steps': 'steps', 'shift': 'shift', 'cfg': 'guidance',
                     'num_frames': 'frames', 'width': 'width', 'height': 'height',
                     'sampler': 'solver'}
    if any(policy[key] != previous['sampling'][target] for key, target in sampling_keys.items()):
        raise ValueError('Completed IT3 sampler differs from the pinned local generation settings')
    stats = CHECKPOINT.stat()
    protocol = dict(previous, cases=cases, workspace=str(ROOT), reference_cache=str(REFERENCE/'cache'),
                    input_cache=str(ROOT/'cache'), expanded_prompt_source=PROMPT_SOURCE,
                    expanded_prompt_sha256=PROMPT_SHA256, generation_prompt_field='generation_caption',
                    scoring_prompt_field='caption', paper=PAPER,
                    scope=('R20IT3-400 request-only T2V on the official expanded VideoPhy2 prompts. '
                           'Published ProPhy Table 1 uses expanded prompts and describes DDIM50. '
                           'This run uses the trained IT3 two-arm CFG5 with its shifted Euler sampler. '
                           'The local AutoEval scores SA against the original VideoPhy2 captions.'))
    protocol['model'] = dict(name=SPEC_NAME, checkpoint=str(CHECKPOINT),
                             checkpoint_bytes=stats.st_size, checkpoint_mtime_ns=stats.st_mtime_ns,
                             design_hash=design, revision=cfg['revision'], step=400,
                             source=str(SOURCE), base_checkpoint=cfg['paths']['wan_checkpoint'],
                             qwen_checkpoint=cfg['paths']['qwen_checkpoint'],
                             task='t2v', precision='bf16', prompt_extension=False)
    protocol['published_prophy_percent'] = {
        'Wan2.1-1.3B + ProPhy': {
            'ALL600': {'pc': 65.0, 'sa': 32.0, 'joint': 26.5},
            'HARD180': {'pc': 48.9, 'sa': 12.2, 'joint': 7.2},
        },
        'CogVideoX-5B + ProPhy': {
            'ALL600': {'pc': 72.5, 'sa': 32.2, 'joint': 26.7},
            'HARD180': {'pc': 52.8, 'sa': 11.7, 'joint': 6.1},
        },
    }
    keys = Counter(caption_key(case['caption']) for case in cases)
    aliases = [[case['id'] for case in cases if caption_key(case['caption']) == key]
               for key, count in keys.items() if count > 1]
    report = dict(cases=len(cases), hard_cases=180, official_prompt_rows=len(keys),
                  exact_short_caption_matches=sum(c['caption'] == c['official_original_caption']
                                                  for c in cases),
                  official_prompt_alias_case_ids=aliases,
                  longest_caption_umt5_tokens=max(lengths),
                  shard_counts=[len(cases[i::SHARDS]) for i in range(SHARDS)],
                  checkpoint=str(CHECKPOINT), expanded_prompt_source=PROMPT_SOURCE,
                  evaluator=previous['evaluation'])
    save(ROOT/'protocol.json', protocol)
    save(ROOT/'input_readiness.json', report)
    print(json.dumps(report))


if __name__ == '__main__':
    main()
