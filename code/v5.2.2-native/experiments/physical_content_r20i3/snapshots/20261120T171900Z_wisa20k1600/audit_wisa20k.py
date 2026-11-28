"""Independently audit the published WISA cache and this run's fixed prefix."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bootstrap
import torch
import yaml

from physical_content.common import atomic_json


ENCODER = 'Qwen3-VL-8B-Instruct'
REVISION = 'r20ft_wisa20k_instruct_v2'
ARMS = ('text', 'null')
PARTS = {
    'base/vae': 'train_cache',
    'base/text': 'train_cache',
    'reasoning/input': 'input_cache',
    'reasoning/words': 'words_cache',
    'reasoning/native_words': 'native_words_cache',
}


def load(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def read(path):
    return json.loads(path.read_text())


def check(condition, label):
    if not condition:
        raise ValueError(label)


def check_arm(root, row, arm, reused):
    sample = row['id']
    name = f'{sample}_{arm}.pt'
    cache = root / 'reasoning'
    value, words, native = (load(cache / part / name)
                            for part in ('input', 'words', 'native_words'))
    check(value['model'] == ENCODER, f'{name}: wrong Qwen encoder')
    if not reused:
        for payload in (value, words):
            check(payload['feature_encoder'] == ENCODER and
                  payload['feature_revision'] == REVISION, f'{name}: feature revision')
    caption = row['caption'] if arm == 'text' else ''
    check(value['sample'] == native['sample'] == sample and
          value['scope'] == native['scope'] == 'request_only' and
          not {'memory', 'relation_vectors', 'image', 'first_image', 'first_rgb',
               'input_canvas'}.intersection(value) and
          value['caption'] == caption and value['request_word_strings'] == caption.split(),
          f'{name}: input provenance')
    check(abs(value['duration'] - (row['pts'][80] - row['pts'][0])) < 1e-5,
          f'{name}: presentation interval')
    strings = [word for relation in value['relations'] for word in (relation.split() or [''])]
    groups = [index for index, relation in enumerate(value['relations'])
              for _ in (relation.split() or [''])]
    check(strings == value['word_strings'] == words['word_strings'] == native['word_strings']
          and value['word_groups'].tolist() == groups and
          all(torch.equal(value[key], words[key])
              for key in ('word_groups', 'word_positions', 'words')),
          f'{name}: lexical alignment')
    for tensor, shape in ((value['words'], (len(strings), 4096)),
                          (value['request_words'], (len(caption.split()), 4096)),
                          (native['native_words'], (len(strings), 3072))):
        check(tensor.shape == shape and torch.isfinite(tensor).all(), f'{name}: tensor')
    check(bool(value['relations']) and
          (arm == 'text' or (not any(value['relations']) and
                             torch.count_nonzero(native['native_words']) == 0)),
          f'{name}: null semantics')
    return str(value['words'].dtype), str(value['request_words'].dtype)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = yaml.safe_load(args.config.read_text())
    original = yaml.safe_load(args.original.read_text())
    paths = cfg['paths']
    root = Path(paths['train_cache'])
    sequence_path = Path(cfg['train']['sample_sequence'])
    manifest_path = root / 'base/manifest.json'
    sequence = read(sequence_path)
    old_ids = set(read(Path(original['train']['sample_sequence']))['ids'])
    check(len(old_ids) == 1600, 'Unexpected original training-membership count')
    rows = read(manifest_path)['records']
    by_id = {row['id']: row for row in rows}
    ready = read(root / 'READY.json')
    validated = read(root / 'reasoning/VALIDATED.json')
    index = Path(paths['qwen_checkpoint']) / 'model.safetensors.index.json'
    index_sha = hashlib.sha256(index.read_bytes()).hexdigest()
    check(ready['training_ready'] and ready['version'] == REVISION and
          ready['feature_encoder'] == validated['feature_encoder'] == ENCODER and
          validated['feature_encoder_index_sha256'] == index_sha and
          validated['records'] == len(by_id) == len(rows) == 20000 and
          validated['arms'] == 40000 and validated['reused'] == len(old_ids) and
          validated['reencoded'] == 18400, 'Published encoder or audit provenance differs')
    check(len(sequence['ids']) == len(sequence['drop']) == len(sequence['sigma']) == len(rows)
          and set(sequence['ids']) == set(by_id) and old_ids <= set(by_id) and
          all(type(drop) is bool for drop in sequence['drop']) and
          all(math.isfinite(sigma) and 0 <= sigma <= 1 for sigma in sequence['sigma']),
          'Published sample sequence is inconsistent')

    old_rows = {row['id']: row for row in
                read(Path(original['paths']['train_cache']) / 'base/manifest.json')['records']}
    for part, original_key in PARTS.items():
        directory = root / part
        expected = ({f'{sample}.pt' for sample in by_id} if part.startswith('base/')
                    else {f'{sample}_{arm}.pt' for sample in by_id for arm in ARMS})
        found = {path.name for path in directory.iterdir() if path.is_file()}
        check(found == expected, f'{directory}: missing or unexpected tensor files')
        source = Path(original['paths'][original_key])
        if part.startswith('base/'):
            source = source / part
        reused_names = ({f'{sample}.pt' for sample in old_ids} if part.startswith('base/')
                        else {f'{sample}_{arm}.pt' for sample in old_ids for arm in ARMS})
        check(all((directory / name).samefile(source / name) for name in reused_names),
              f'{directory}: an original tensor was replaced')
    check((root / 'base/null_text.pt').samefile(
        Path(original['paths']['train_cache']) / 'base/null_text.pt'), 'Shared null UMT5 changed')

    for row in rows:
        sample = row['id']
        pts = row['pts']
        geometry = row['geometry']
        check(row['split'] == 'train' and row['caption'] and len(pts) == 81 and
              all(math.isfinite(t) for t in pts) and
              all(left < right for left, right in zip(pts, pts[1:])) and
              (geometry['h'], geometry['w']) == (480, 832), f'{sample}: training geometry')
        if sample in old_ids:
            check(all(row[key] == old_rows[sample][key] for key in
                      ('caption', 'pts', 'geometry', 'cache_signature')),
                  f'{sample}: original data parameters changed')
    del rows, old_rows
    print('Verified membership, timestamps, and all original tensor links', flush=True)

    selected = sequence['ids'][:cfg['train']['sample_sequence_prefix']]
    check(len(selected) == cfg['train']['max_updates'] * cfg['train']['gradient_accumulation'],
          'Wrong optimizer budget for the fixed sequence')

    def inspect(sample):
        row = by_id[sample]
        reused = sample in old_ids
        return reused, [check_arm(root, row, arm, reused) for arm in ARMS]

    qwen_dtypes = {False: Counter(), True: Counter()}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for index, (reused, dtypes) in enumerate(pool.map(inspect, selected), 1):
            qwen_dtypes[reused].update('/'.join(pair) for pair in dtypes)
            if index % 800 == 0:
                print(f'Checked both condition arms for {index}/{len(selected)} clips', flush=True)

    base_stats = {}
    rng = random.Random(cfg['train']['seed'])
    for label, legacy in (('reused', True), ('new', False)):
        candidates = [sample for sample in selected if (sample in old_ids) == legacy]
        sampled = rng.sample(candidates, 128)
        text_dtypes = Counter()
        for sample in sampled:
            latent = load(root / 'base/vae' / f'{sample}.pt')['latent']
            text = load(root / 'base/text' / f'{sample}.pt')
            check(latent.shape == (1, 48, 21, 30, 52) and latent.dtype == torch.float32 and
                  torch.isfinite(latent).all() and text.ndim == 2 and
                  1 <= text.shape[0] <= 512 and text.shape[1] == 4096 and
                  torch.isfinite(text).all(), f'{sample}: base VAE or UMT5 payload')
            text_dtypes[str(text.dtype)] += 1
        base_stats[label] = dict(typed_samples=len(sampled), text_dtypes=dict(text_dtypes))
    result = dict(passed=True, manifest_records=20000, published_verified_arms=40000,
                  resized_canvas=[832, 480], frames=81, preserved_original_records=1600,
                  selected_training_clips=len(selected),
                  selected_original_clips=sum(sample in old_ids for sample in selected),
                  selected_null_conditions=sum(sequence['drop'][:len(selected)]),
                  independently_checked_arms=len(selected) * len(ARMS),
                  encoder=ENCODER, feature_revision=REVISION, encoder_index_sha256=index_sha,
                  qwen_tensor_dtypes={'reused': dict(qwen_dtypes[True]),
                                      'new': dict(qwen_dtypes[False])},
                  base_tensor_checks=base_stats)
    atomic_json(result, args.output)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
