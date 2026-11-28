"""Read-only source/token/native-word correspondence for the authorized data.

Loads existing text/word caches and the local tokenizer only. No latent/video,
language-model inference, new reasoning, feature encoding, or cache write.
"""
import json
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from experiments.physical_content_r20i8.physical_content.training_utils import condition_schedule
from experiments.physical_content_r20i8.physical_content.conditions import SourceConditionTokenizer
from experiments.physical_content_r20i7.physical_content.data import (
    TrainingData, CachedReasoning)
from experiments.physical_content_r20i7.evaluation_inputs import protocol


def main():
    from transformers import AutoTokenizer
    torch.set_num_threads(2)
    cfg = json.loads((ROOT/'analysis/r20it7_parallel_ffn_20261125/candidate.json').read_text())
    tokenizer = AutoTokenizer.from_pretrained(
        cfg['paths']['qwen_checkpoint'], local_files_only=True)
    tokenize = SourceConditionTokenizer(tokenizer, device='cpu')
    data, cache = TrainingData(cfg), CachedReasoning(cfg, device='cpu')
    arms = condition_schedule(cfg['train'])
    maximum_tokens = maximum_words = 0

    def check(source):
        nonlocal maximum_tokens, maximum_words
        tokens = tokenize(source)
        if tokens is None:
            raise ValueError('A positive source was unexpectedly empty')
        native = source['native_condition']
        if native.ndim == 3:
            if native.shape[0] != 1:
                raise ValueError('One unchanged source per example')
            native = native[0]
        if (tokens.word_indices.numel() != len(source['word_strings'])
                or native.shape != (len(source['word_strings']), 3072)
                or tokens.reasoning_text != '\n'.join(source['relations'])
                or not bool(tokens.reasoning_mask[tokens.word_indices].all())):
            raise ValueError('Original reasoning words and their native rows differ')
        maximum_tokens = max(maximum_tokens, tokens.input_ids.shape[1])
        maximum_words = max(maximum_words, len(source['word_strings']))

    null_count, repaired = 0, []
    for index, row in enumerate(data.rows):
        sample = dict(id=row['id'], caption=row['caption'])
        check(cache.input(sample))
        if row['id'] in cache.reviewed_samples:
            repaired.append(row['id'])
        if arms[index] == 'joint_null':
            if tokenize(cache.input(sample, drop=True)) is not None:
                raise ValueError('Joint-null unexpectedly encoded a physical source')
            null_count += 1
        if (index+1) % 400 == 0:
            print(f'Source correspondence {index+1}/1600', flush=True)

    _, cases = protocol('videophy60')
    for case in cases:
        suite = 'videophy40' if int(case['id'][2:]) <= 40 else 'videophy60'
        folder = Path(cfg['paths']['inference_evidence'])/f'{suite}_{case["id"]}'
        source = torch.load(folder/'positive.pt', map_location='cpu', weights_only=True)
        if source['caption'] != case['caption']:
            raise ValueError('Evaluation source belongs to a different original caption')
        check(source)
        empty = torch.load(folder/'negative.pt', map_location='cpu', weights_only=True)
        if empty['caption'] != '' or tokenize(empty) is not None:
            raise ValueError('Evaluation CFG null differs from the empty physical condition')

    report = dict(status='passed_existing_source_correspondence',
        source_schema='R20-full-context-source-word-queries-chat-v2',
        original_unique_training_samples=len(data.rows),
        actual_training_null_cases_checked=null_count,
        unchanged_fixed_evaluation_cases=len(cases), repaired_sources=sorted(repaired),
        maximum_rendered_tokens=maximum_tokens, maximum_original_words=maximum_words,
        every_original_reasoning_word_has_one_native_row=True,
        original_reasoning_text_unchanged=True, new_feature_encoding=False,
        caches_modified=False, model_or_video_loaded=False,
        quality_or_reasoning_efficacy_proven=False)
    (HERE/'reports/existing_source_alignment_checks.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
