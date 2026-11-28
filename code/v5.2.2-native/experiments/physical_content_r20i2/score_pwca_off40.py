#!/usr/bin/env python3
"""Standalone 40-case VideoPhy2 scorer for the R20IT2 PWCA-off ablation.

This program is independent of the formal 70743 scoring stage:

  - reads <root>/manifest.json (40 cases + the frozen evaluation config);
  - scores SA and PC with the same frozen mPLUG-Owl VideoPhy2 AutoEval
    checkpoint used by tools/evaluate_videophy2.py;
  - caches each per-case record as standalone.sa.json / standalone.pc.json;
  - writes scores_standalone.json (never scores.json);
  - optionally compares against the same-checkpoint normal 40 scores.

The formal pipeline's own planned.sa.json / planned.pc.json / scores.json are
never touched, so its scoring remains authoritative.

Typical use (pick a free GPU with CUDA_VISIBLE_DEVICES):

  CUDA_VISIBLE_DEVICES=5 /home/liuzhirui/miniconda3/envs/physvid/bin/python -I \
    physical_content_r20i2/score_pwca_off40.py --check-only

  CUDA_VISIBLE_DEVICES=5 /home/liuzhirui/miniconda3/envs/physvid/bin/python -I \
    physical_content_r20i2/score_pwca_off40.py --limit 2

  CUDA_VISIBLE_DEVICES=5 /home/liuzhirui/miniconda3/envs/physvid/bin/python -I \
    physical_content_r20i2/score_pwca_off40.py

The mPLUG-Owl checkpoint is ~20 GB; the default GPU guard refuses a device
with less than 18 GiB free unless --allow-busy-gpu is passed.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parents[1]
TOOLS = BASE / 'tools'
DEFAULT_ROOT = ROOT / 'inference_outputs/r20it2_dual_branch400/step0400_seed42_pwca_off/videophy40'
DEFAULT_NORMAL = ROOT / 'inference_outputs/r20it2_dual_branch400/step0400_seed42/videophy40'
TASKS = ('sa', 'pc')
EXPECTED_CASES = 40


def fail(message: str) -> "NoReturn":
    raise SystemExit(f'ERROR: {message}')


def load_preflight(root: Path, selected: list[str] | None, limit: int | None):
    manifest_path = root / 'manifest.json'
    if not manifest_path.is_file():
        fail(f'missing manifest: {manifest_path}')
    manifest = json.loads(manifest_path.read_text())
    cases = manifest.get('cases')
    evaluation = manifest.get('evaluation')
    if not isinstance(cases, list) or not isinstance(evaluation, dict):
        fail('manifest does not contain cases/evaluation')
    if len(cases) != EXPECTED_CASES:
        fail(f'expected {EXPECTED_CASES} cases, got {len(cases)}')
    ids = [case.get('id') for case in cases]
    if any(not isinstance(case_id, str) for case_id in ids):
        fail('every case needs a string id')
    if len(set(ids)) != len(ids):
        fail('duplicate case ids in manifest')

    for key in ('code', 'checkpoint', 'num_frames', 'generation', 'joint_threshold', 'seed'):
        if key not in evaluation:
            fail(f'evaluation.{key} is missing')
    if not Path(evaluation['code']).is_dir():
        fail(f"evaluation code directory missing: {evaluation['code']}")
    if not Path(evaluation['checkpoint']).is_dir():
        fail(f"evaluation checkpoint missing: {evaluation['checkpoint']}")

    selected_cases = cases
    if selected:
        wanted = set(selected)
        unknown = wanted - set(ids)
        if unknown:
            fail(f'unknown cases: {sorted(unknown)}')
        selected_cases = [case for case in cases if case['id'] in wanted]
    if limit is not None:
        if limit < 1:
            fail('--limit must be positive')
        selected_cases = selected_cases[:limit]

    videos = []
    for case in selected_cases:
        video = root / 'cases' / case['id'] / 'planned.mp4'
        if not video.is_file():
            fail(f'missing video: {video}')
        if video.stat().st_size == 0:
            fail(f'empty video: {video}')
        videos.append(video)
    return manifest, cases, selected_cases, evaluation, videos


def gpu_guard(min_free_gib: float, allow_busy: bool):
    import torch
    if not torch.cuda.is_available():
        fail('CUDA is not available in this interpreter')
    torch.cuda.init()
    torch.cuda.set_device(0)
    name = torch.cuda.get_device_name(0)
    free, total = torch.cuda.mem_get_info(0)
    free_gib, total_gib = free / 2**30, total / 2**30
    record = dict(device=name, free_gib=round(free_gib, 2),
                  total_gib=round(total_gib, 2),
                  min_free_gib=min_free_gib)
    print(json.dumps(dict(kind='gpu', **record)), flush=True)
    if free_gib < min_free_gib and not allow_busy:
        fail(f'only {free_gib:.2f} GiB free on {name}; need {min_free_gib:.2f} GiB. '
             'Choose a free GPU with CUDA_VISIBLE_DEVICES or pass --allow-busy-gpu.')
    return record


def load_evaluator(evaluation: dict):
    import numpy as np
    import torch
    sys.path.insert(0, evaluation['code'])
    from transformers.models.llama.tokenization_llama import LlamaTokenizer
    from mplug_owl_video.modeling_mplug_owl import MplugOwlForConditionalGeneration
    from mplug_owl_video.processing_mplug_owl import MplugOwlProcessor, MplugOwlImageProcessor
    from template import PROMPT_SA, PROMPT_PHYSICS

    checkpoint = evaluation['checkpoint']
    tokenizer = LlamaTokenizer.from_pretrained(checkpoint, local_files_only=True)
    processor = MplugOwlProcessor(
        MplugOwlImageProcessor.from_pretrained(checkpoint, local_files_only=True),
        tokenizer)
    model = MplugOwlForConditionalGeneration.from_pretrained(
        checkpoint, torch_dtype=torch.bfloat16, device_map={'': 'cpu'},
        local_files_only=True).eval().cuda()
    return dict(model=model, processor=processor, tokenizer=tokenizer,
                prompts={'sa': PROMPT_SA, 'pc': PROMPT_PHYSICS},
                np=np, torch=torch)


def parse_score(raw: str) -> int:
    """Same parser as tools/evaluate_videophy2.py."""
    import re
    match = re.fullmatch(
        r'\s*(?:score\s*[:=]\s*)?(one|two|three|four|five|[1-5])\s*[.!]?\s*',
        raw, re.I)
    if not match:
        raise ValueError(f'Unparsed evaluator output: {raw!r}')
    text = match.group(1).lower()
    return int(text) if text.isdigit() else ['one', 'two', 'three', 'four', 'five'].index(text) + 1


def score_case(case: dict, root: Path, evaluation: dict, evaluator: dict,
               reuse_cache: bool):
    torch, np = evaluator['torch'], evaluator['np']
    case_dir = root / 'cases' / case['id']
    values = {}
    raws = {}
    for task in TASKS:
        cache = case_dir / f'standalone.{task}.json'
        if reuse_cache and cache.is_file():
            record = json.loads(cache.read_text())
            if record.get('case_id') != case['id'] or record.get('task') != task:
                fail(f'cache identity differs: {cache}')
            values[task], raws[task] = int(record['score']), record.get('raw')
            continue
        random.seed(evaluation['seed'])
        np.random.seed(evaluation['seed'])
        torch.manual_seed(evaluation['seed'])
        prompt = (evaluator['prompts']['sa'].format(caption=case['caption'])
                  if task == 'sa' else evaluator['prompts']['pc'])
        inputs = evaluator['processor'](
            text=[prompt], videos=[str(case_dir / 'planned.mp4')],
            num_frames=evaluation['num_frames'], return_tensors='pt')
        inputs = {key: (value.to(torch.bfloat16) if value.dtype == torch.float32
                        else value).cuda()
                  for key, value in inputs.items()}
        with torch.inference_mode():
            output = evaluator['model'].generate(
                **inputs, **evaluation['generation'])
        raw = evaluator['tokenizer'].decode(
            output[0].tolist(), skip_special_tokens=True)
        score = parse_score(raw)
        record = dict(task=task, raw=raw, score=score, case_id=case['id'])
        cache.write_text(json.dumps(record, indent=2))
        values[task], raws[task] = score, raw
        del inputs, output
    return dict(id=case['id'], caption=case['caption'],
                sa=values['sa'], pc=values['pc'],
                raw=raws)


def aggregate(rows: list[dict], threshold: int) -> dict:
    count = len(rows)
    joint = sum(row['sa'] >= threshold and row['pc'] >= threshold for row in rows)
    return dict(
        count=count,
        sa_mean=sum(row['sa'] for row in rows) / count,
        pc_mean=sum(row['pc'] for row in rows) / count,
        sa_pass_rate=sum(row['sa'] >= threshold for row in rows) / count,
        pc_pass_rate=sum(row['pc'] >= threshold for row in rows) / count,
        joint=joint,
        joint_pass_rate=joint / count,
        pass_threshold=threshold)


def sign_p(wins: int, losses: int) -> float:
    count = wins + losses
    if count == 0:
        return 1.0
    tail = sum(math.comb(count, index) for index in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / 2 ** count)


def compare_with_normal(rows: list[dict], normal_root: Path,
                        threshold: int) -> dict | None:
    path = normal_root / 'scores.json'
    if not path.is_file():
        return dict(status='unavailable', reason=f'missing {path}')
    normal_value = json.loads(path.read_text())
    normal = {row['id']: row for row in normal_value.get('cases', [])}
    ids = [row['id'] for row in rows]
    missing = set(ids) - set(normal)
    if missing:
        return dict(status='unavailable', reason=f'normal scores missing {sorted(missing)}')
    normal_rows = [dict(id=case_id, sa=int(normal[case_id]['sa']),
                        pc=int(normal[case_id]['pc'])) for case_id in ids]
    standalone = {row['id']: row for row in rows}
    result = dict(
        normal=aggregate(normal_rows, threshold),
        standalone=aggregate(rows, threshold),
        source=str(path))
    result['delta_normal_minus_standalone'] = {
        metric: result['normal'][f'{metric}_mean'] - result['standalone'][f'{metric}_mean']
        for metric in ('sa', 'pc')}
    for metric in ('sa', 'pc'):
        wins = sum(normal[case_id][metric] > standalone[case_id][metric]
                   for case_id in ids)
        losses = sum(normal[case_id][metric] < standalone[case_id][metric]
                     for case_id in ids)
        ties = len(ids) - wins - losses
        result[f'{metric}_paired'] = dict(
            normal_wins=wins, ties=ties, normal_losses=losses,
            sign_test_p=sign_p(wins, losses))
    normal_joint = {case_id for case_id in ids
                    if normal[case_id]['sa'] >= threshold
                    and normal[case_id]['pc'] >= threshold}
    off_joint = {case_id for case_id in ids
                 if standalone[case_id]['sa'] >= threshold
                 and standalone[case_id]['pc'] >= threshold}
    result['joint_gained'] = sorted(normal_joint - off_joint)
    result['joint_lost'] = sorted(off_joint - normal_joint)
    result['per_case'] = [
        dict(id=case_id,
             normal_sa=int(normal[case_id]['sa']),
             normal_pc=int(normal[case_id]['pc']),
             standalone_sa=int(standalone[case_id]['sa']),
             standalone_pc=int(standalone[case_id]['pc']),
             delta_sa=int(normal[case_id]['sa']) - int(standalone[case_id]['sa']),
             delta_pc=int(normal[case_id]['pc']) - int(standalone[case_id]['pc']))
        for case_id in ids]
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT,
                        help='folder with manifest.json and cases/<id>/planned.mp4')
    parser.add_argument('--normal-root', type=Path, default=DEFAULT_NORMAL,
                        help='same-checkpoint normal videophy40 folder')
    parser.add_argument('--output', type=Path,
                        help='default: <root>/scores_standalone.json (or _subsetN)')
    parser.add_argument('--cases', nargs='+', help='only these case ids')
    parser.add_argument('--limit', type=int, help='only the first N selected cases')
    parser.add_argument('--check-only', action='store_true',
                        help='validate manifest/paths/videos; do not load the model')
    parser.add_argument('--no-cache', action='store_true',
                        help='ignore standalone.<task>.json caches and rescore')
    parser.add_argument('--no-compare', action='store_true',
                        help='do not compare with the normal 40 scores')
    parser.add_argument('--allow-busy-gpu', action='store_true',
                        help='skip the free-memory guard')
    parser.add_argument('--min-free-gib', type=float, default=18.0,
                        help='required free GPU memory (default 18 GiB)')
    args = parser.parse_args(argv)

    manifest, all_cases, selected_cases, evaluation, videos = load_preflight(
        args.root, args.cases, args.limit)
    plan = dict(
        root=str(args.root.resolve()), normal_root=str(args.normal_root.resolve()),
        manifest=str((args.root / 'manifest.json').resolve()),
        selected_case_count=len(selected_cases),
        total_manifest_cases=len(all_cases),
        video_count=len(videos), evaluation=dict(
            code=evaluation['code'], checkpoint=evaluation['checkpoint'],
            num_frames=evaluation['num_frames'], seed=evaluation['seed'],
            generation=evaluation['generation'],
            joint_threshold=evaluation['joint_threshold']))
    if args.check_only:
        print(json.dumps(dict(kind='preflight', ok=True, **plan),
                         ensure_ascii=False, indent=2))
        return

    gpu = gpu_guard(args.min_free_gib, args.allow_busy_gpu)
    print(json.dumps(dict(kind='evaluator_loading', **plan), ensure_ascii=False),
          flush=True)
    started = time.monotonic()
    evaluator = load_evaluator(evaluation)
    rows = []
    for index, case in enumerate(selected_cases, 1):
        begin = time.monotonic()
        row = score_case(case, args.root, evaluation, evaluator,
                         reuse_cache=not args.no_cache)
        rows.append(row)
        print(json.dumps(dict(kind='case', index=index, total=len(selected_cases),
                              id=row['id'], sa=row['sa'], pc=row['pc'],
                              seconds=round(time.monotonic() - begin, 2))),
              flush=True)

    threshold = int(evaluation['joint_threshold'])
    summary = aggregate(rows, threshold)
    summary.update(
        scope=manifest.get('scope'),
        checkpoint=manifest.get('checkpoint'),
        source=str(args.root.resolve()),
        training_verifier_is_independent=True,
        standalone=True,
        evaluator=dict(code=evaluation['code'],
                       checkpoint=evaluation['checkpoint'],
                       num_frames=evaluation['num_frames'],
                       seed=evaluation['seed'],
                       generation=evaluation['generation']))
    result = dict(kind='standalone_videophy40', **plan,
                  gpu=gpu, summary=summary, cases=rows,
                  seconds=round(time.monotonic() - started, 2))
    if not args.no_compare:
        result['comparison_to_normal'] = compare_with_normal(
            rows, args.normal_root, threshold)

    output = args.output
    if output is None:
        suffix = '' if len(selected_cases) == EXPECTED_CASES else f'_subset{len(selected_cases)}'
        output = args.root / f'scores_standalone{suffix}.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    compact = dict(kind=result['kind'], output=str(output),
                   cases=len(rows), summary=summary)
    if result.get('comparison_to_normal'):
        comparison = result['comparison_to_normal']
        compact['comparison_to_normal'] = {
            key: comparison[key] for key in
            ('normal', 'standalone', 'delta_normal_minus_standalone',
             'sa_paired', 'pc_paired', 'joint_gained', 'joint_lost')
            if key in comparison}
    print(json.dumps(compact, ensure_ascii=False, indent=2))
    return result


if __name__ == '__main__':
    main()
