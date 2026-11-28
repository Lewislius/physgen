"""Prepare R20IT2 request-only evidence for the ProPhy/VideoPhy2 600-case list.

Per shard:
  1. Qwen3-VL-8B-Instruct writes 1-4 physical relations for each caption and
     extracts the request/reasoning word hidden states (4096-d).
  2. Frozen T5 + Wan text_embedding produces the native per-relation word
     vectors (3072-d), the caption/null T5 context, times, and deterministic
     42+index noise.

Only request text is used. No image, future video, API call, or benchmark
score enters the evidence.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from common import (CACHE, I2, NULL_EVIDENCE, T2V_DURATION, aggregate,
                    case_seed, gpu_guard, plan, save, save_torch)

sys.path.insert(0, str(I2))
import bootstrap  # noqa: F401
from physical_content.wan_loader import ensure_wan_namespace

QWEN = '/home/liuzhirui/model/Qwen3-VL/Qwen3-VL-8B-Instruct'
WAN = Path('/home/liuzhirui/model/Wan2.2/Wan2.2-TI2V-5B')
REVISION = 'NoChunks-v2-20261111'

TASK = (
    'The request describes the future video to generate. Give only the physical '
    'dependencies needed to realize that process. Return one to four numbered '
    'sentences, each at most 24 words. Each should connect a relevant cause, '
    'contact, or material condition to an observable response and any essential '
    'property that must persist. Prioritize the requested transition over '
    'incidental details. Do not invent causes, measurements, timing, or unseen '
    'facts. No introduction or law names.'
)


def parse_relations(text):
    values = []
    for line in text.splitlines():
        match = re.match(r'\s*(?:\d+[\).\s]+|[-*]\s+)(.+?)\s*$', line)
        if match:
            values.append(match.group(1).strip())
    if not values:
        values = [line.strip() for line in text.splitlines() if line.strip()]
    values = [value for value in values if value][:4]
    if not values:
        raise ValueError('Qwen returned no physical sentences')
    return values


def word_spans(text, offsets, span, relation, hidden):
    start = text.index(span)
    if relation:
        start = start + len(span) - len(relation)
        end = start + len(relation)
    else:
        end = start + len(span)
    words, positions = [], []
    matches = list(re.finditer(r'\S+', relation)) if relation else []
    if not matches:
        index = ((offsets[:, 1] > start) & (offsets[:, 0] < end)).nonzero().flatten()
        if not len(index):
            raise ValueError('Empty relation slot has no Qwen delimiter token')
        index = index.to(hidden.device)
        return [hidden.index_select(0, index).float().mean(0)], [int(index[0])]
    for match in matches:
        a, b = start + match.start(), start + match.end()
        index = ((offsets[:, 1] > a) & (offsets[:, 0] < b)).nonzero().flatten()
        if not len(index):
            raise ValueError('A physical word has no Qwen token')
        index = index.to(hidden.device)
        words.append(hidden.index_select(0, index).float().mean(0))
        positions.append(int(index[0]))
    return words, positions


def build_positive(model, tokenizer, caption, duration, sample):
    import torch
    request = caption or 'No text request.'
    body = (f'Request: {request}\n'
            f'Presentation interval: {duration:.3f} seconds.\n')
    prompt = body + TASK
    rendered = tokenizer.apply_chat_template(
        [{'role': 'user', 'content': prompt}], tokenize=False,
        add_generation_prompt=True)
    encoded = tokenizer(rendered, return_tensors='pt', add_special_tokens=False)
    encoded = {key: value.to('cuda') for key, value in encoded.items()}
    generated = model.generate(
        **encoded, max_new_tokens=192, do_sample=False, top_k=None,
        top_p=None, temperature=None, use_cache=True,
        pad_token_id=tokenizer.eos_token_id)
    analysis = tokenizer.decode(
        generated[0, encoded['input_ids'].shape[1]:],
        skip_special_tokens=True).strip()
    used_fallback = False
    try:
        relations = parse_relations(analysis)
    except ValueError:
        relations = [caption]
        analysis = f'1. {caption}'
        used_fallback = True
    spans = [f'[RELATION {i + 1}] {value}' for i, value in enumerate(relations)]
    feature_text = (f'Request: {request}\n'
                    f'Presentation interval: {duration:.3f} seconds.\n'
                    'Conditional physical analysis:\n' + '\n'.join(spans))
    encoded = tokenizer(feature_text, add_special_tokens=False,
                        return_offsets_mapping=True, return_tensors='pt')
    offsets = encoded.pop('offset_mapping')[0]
    ids = encoded['input_ids'].to('cuda')
    mask = encoded['attention_mask'].to('cuda')
    hidden = model.model(input_ids=ids, attention_mask=mask,
                         use_cache=False, return_dict=True).last_hidden_state[0]
    words, groups, positions, strings = [], [], [], []
    for group, (span, relation) in enumerate(zip(spans, relations)):
        values, where = word_spans(feature_text, offsets, span, relation, hidden)
        relation_words = relation.split() if relation else ['']
        if len(values) != len(relation_words):
            raise ValueError('Relation word count changed during tokenization')
        for value, position, word in zip(values, where, relation_words):
            words.append(value)
            groups.append(group)
            positions.append(position)
            strings.append(word)
    caption_start = feature_text.index('Request: ') + len('Request: ')
    request_words, request_strings = [], []
    for match in re.finditer(r'\S+', request):
        a, b = caption_start + match.start(), caption_start + match.end()
        index = ((offsets[:, 1] > a) & (offsets[:, 0] < b)).nonzero().flatten()
        if not len(index):
            raise ValueError('A request word has no Qwen token')
        index = index.to(hidden.device)
        request_words.append(hidden.index_select(0, index).float().mean(0))
        request_strings.append(match.group())
    return dict(
        sample=sample, caption=caption, relations=relations,
        analysis=analysis, analysis_complete=not used_fallback,
        reasoning_fallback=used_fallback,
        words=torch.stack(words).float(),
        word_groups=torch.tensor(groups, dtype=torch.long),
        word_positions=torch.tensor(positions, dtype=torch.long),
        word_strings=strings,
        request_words=torch.stack(request_words).float(),
        request_word_strings=request_strings,
        scope='request_only', duration=duration,
        model='Qwen3-VL-8B-Instruct', revision=REVISION)


def word_features(text, offsets, hidden, begin, content):
    values, positions, strings = [], [], []
    for match in re.finditer(r'\S+', content):
        selected = ((offsets[:, 1] > begin + match.start()) &
                    (offsets[:, 0] < begin + match.end())).nonzero().flatten()
        if not len(selected):
            raise ValueError('A source word was truncated')
        values.append(hidden[selected.to(hidden.device)].float().mean(0).cpu())
        positions.append(int(selected[0]))
        strings.append(match.group())
    return values, positions, strings


def qwen_stage(cases, cache, limit):
    import torch
    from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration
    from transformers.utils import logging as transformer_logging
    pending = [case for case in cases
               if not (cache / case['id'] / 'qwen_positive.pt').is_file()]
    if limit:
        pending = pending[:limit]
    if not pending:
        return
    transformer_logging.disable_progress_bar()
    tokenizer = AutoTokenizer.from_pretrained(QWEN, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        QWEN, dtype=torch.bfloat16, device_map={'': 'cuda'},
        attn_implementation='sdpa', local_files_only=True,
        low_cpu_mem_usage=True).eval().requires_grad_(False)
    started = time.monotonic()
    with torch.inference_mode():
        for index, case in enumerate(pending):
            value = build_positive(model, tokenizer, case['caption'],
                                   T2V_DURATION, case['id'])
            save_torch(value, cache / case['id'] / 'qwen_positive.pt')
            print(json.dumps(dict(stage='qwen', case=case['id'],
                                  index=index + 1, total=len(pending),
                                  seconds=time.monotonic() - started)), flush=True)
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()


def t5_stage(cases, cache, limit, protocol):
    import torch
    pending = [case for case in cases
               if not (cache / case['id'] / 'ready.json').is_file()]
    if limit:
        pending = pending[:limit]
    if not pending:
        return
    ensure_wan_namespace({'paths': {'wan_code': '/home/liuzhirui/model/Wan2.2'}})
    from wan.modules.t5 import T5EncoderModel
    sys.path.insert(0, str(I2.parent / 'physics_content_v10_impl'))
    from prepare_native_t2v import native_embedding
    encoder = T5EncoderModel(
        text_len=512, dtype=torch.bfloat16, device='cuda',
        checkpoint_path=str(WAN / 'models_t5_umt5-xxl-enc-bf16.pth'),
        tokenizer_path=str(WAN / 'google/umt5-xxl'))
    native = native_embedding('cuda')
    negative_template = torch.load(NULL_EVIDENCE, map_location='cpu',
                                   weights_only=True)
    started = time.monotonic()
    with torch.inference_mode():
        for index, case in enumerate(pending):
            folder = cache / case['id']
            value = torch.load(folder / 'qwen_positive.pt',
                               map_location='cpu', weights_only=True)
            features = []
            for relation in value['relations']:
                clean = encoder.tokenizer._clean(relation)
                encoded = encoder.tokenizer.tokenizer(
                    clean, return_tensors='pt', return_offsets_mapping=True,
                    add_special_tokens=True, padding=False, truncation=False)
                offsets = encoded.pop('offset_mapping')[0]
                if encoded['input_ids'].shape[1] > 512:
                    raise ValueError('A relation exceeds the native T5 context')
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    hidden = encoder.model(
                        encoded['input_ids'].to('cuda'),
                        encoded['attention_mask'].to('cuda'))
                    target = native(hidden).float()[0]
                part, _, _ = word_features(clean, offsets, target, 0, clean)
                features.extend(part)
            if len(features) != len(value['word_strings']):
                raise ValueError('Native and Qwen physical word alignment differs')
            value['native_condition'] = torch.stack(features).to(torch.bfloat16)
            save_torch(value, folder / 'positive.pt')
            negative = copy.deepcopy(negative_template)
            negative['sample'] = case['id']
            negative['duration'] = T2V_DURATION
            negative['revision'] = REVISION
            save_torch(negative, folder / 'negative.pt')
            text, null_text = [], []
            for caption in (case['caption'], ''):
                clean = encoder.tokenizer._clean(caption)
                encoded = encoder.tokenizer.tokenizer(
                    clean, return_tensors='pt', add_special_tokens=True,
                    padding=False, truncation=False)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    hidden = encoder.model(
                        encoded['input_ids'].to('cuda'),
                        encoded['attention_mask'].to('cuda'))
                text.append(hidden.float()[0])
            save_torch(dict(text=text[0][None], null_text=text[1][None],
                            times=torch.linspace(0, T2V_DURATION, 21),
                            valid=torch.ones(30, 52)),
                       folder / 'conditions.pt')
            generator = torch.Generator().manual_seed(
                case_seed(protocol['sampling']['seed'], case['index']))
            noise = torch.randn((1, 48, 21, 30, 52), generator=generator)
            save_torch(noise, folder / 'noise.pt')
            save(folder / 'ready.json', dict(
                id=case['id'], caption=case['caption'], duration=T2V_DURATION,
                scope='request_only', revision=REVISION,
                feature_encoder=QWEN,
                native_encoder='official frozen T5 then official Wan text_embedding',
                reasoning_model='Qwen3-VL-8B-Instruct',
                seed=case_seed(protocol['sampling']['seed'], case['index']),
                api_calls=0))
            print(json.dumps(dict(stage='t5', case=case['id'],
                                  index=index + 1, total=len(pending),
                                  seconds=time.monotonic() - started)), flush=True)
    del encoder, native
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, default=ROOT / 'protocol.json')
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        raise ValueError('shard must be in [0, shards)')
    protocol = plan(args.protocol)
    cases = [case for index, case in enumerate(protocol['cases'])
             if index % args.shards == args.shard]
    job = ROOT / 'jobs' / os.getenv('DET_EXPERIMENT_ID', 'local')
    job = job / f'prepare_shard{args.shard}'
    job.mkdir(parents=True, exist_ok=True)
    gpu_guard(job)
    CACHE.mkdir(parents=True, exist_ok=True)
    qwen_stage(cases, CACHE, args.limit)
    t5_stage(cases, CACHE, args.limit, protocol)
    save(job / 'status.json', dict(status='completed', shard=args.shard,
                                   shards=args.shards, cases=len(cases),
                                   protocol=str(args.protocol)))


if __name__ == '__main__':
    main()
