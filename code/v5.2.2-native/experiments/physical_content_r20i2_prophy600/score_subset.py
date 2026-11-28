"""Score the currently generated ProPhy subset with the same VideoPhy2 AutoEval.

Compares R20IT2 and the local ProPhy/Wan2.1 baseline on the exact same case ids.
Writes scores_subset.json; per-case sa.json/pc.json are cached in the case folders.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from common import (OUTPUT, aggregate, gpu_guard, physvid_score, plan, save)

BASELINE = (ROOT.parent / 'physical_content_v7/prophy_wan21_t2v_1_3b/'
            'outputs/wan21_t2v_1_3b/scores.json')


def generated_cases(root: Path):
    cases = []
    for folder in sorted((root / 'cases').iterdir()):
        if (folder / 'video.mp4').is_file() and (folder / 'video.json').is_file():
            cases.append(folder.name)
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, default=ROOT / 'protocol.json')
    parser.add_argument('--output-root', type=Path, default=OUTPUT)
    parser.add_argument('--output', type=Path,
                        default=OUTPUT / 'scores_subset.json')
    parser.add_argument('--baseline', type=Path, default=BASELINE)
    args = parser.parse_args()
    protocol = plan(args.protocol)
    by_id = {case['id']: case for case in protocol['cases']}
    ids = generated_cases(args.output_root)
    if not ids:
        raise SystemExit('No generated videos')
    job = ROOT / 'jobs' / 'local_subset'
    job.mkdir(parents=True, exist_ok=True)
    gpu_guard(job)
    cfg = protocol['evaluation']
    sys.path.insert(0, cfg['code'])
    import torch
    from transformers.models.llama.tokenization_llama import LlamaTokenizer
    from mplug_owl_video.modeling_mplug_owl import MplugOwlForConditionalGeneration
    from mplug_owl_video.processing_mplug_owl import MplugOwlImageProcessor, MplugOwlProcessor
    from template import PROMPT_SA, PROMPT_PHYSICS

    torch.set_num_threads(4)
    torch.manual_seed(cfg['seed'])
    torch.cuda.manual_seed_all(cfg['seed'])
    checkpoint = cfg['checkpoint']
    tokenizer = LlamaTokenizer.from_pretrained(checkpoint, local_files_only=True)
    processor = MplugOwlProcessor(
        MplugOwlImageProcessor.from_pretrained(checkpoint, local_files_only=True),
        tokenizer)
    model = MplugOwlForConditionalGeneration.from_pretrained(
        checkpoint, torch_dtype=torch.bfloat16, device_map={'': 'cpu'},
        local_files_only=True).eval().cuda()
    started = time.monotonic()
    rows = []
    for index, case_id in enumerate(ids, 1):
        case = by_id[case_id]
        folder = args.output_root / 'cases' / case_id
        row = dict(id=case_id, caption=case['caption'],
                   is_hard=case['is_hard'])
        for task in ('sa', 'pc'):
            path = folder / f'{task}.json'
            if path.is_file():
                record = json.loads(path.read_text())
            else:
                prompt = (PROMPT_SA.format(caption=case['caption'].strip())
                          if task == 'sa' else PROMPT_PHYSICS)
                inputs = processor(text=[prompt],
                                   videos=[str(folder / 'video.mp4')],
                                   num_frames=cfg['num_frames'],
                                   return_tensors='pt')
                inputs = {k: (v.to(torch.bfloat16) if v.dtype == torch.float32
                              else v).cuda()
                          for k, v in inputs.items()}
                with torch.inference_mode():
                    result = model.generate(**inputs, **cfg['generation'])
                raw = tokenizer.decode(result[0], skip_special_tokens=True)
                record = dict(task=task, raw=raw, score=physvid_score(raw),
                              case=case_id, evaluator=cfg)
                save(path, record)
            row[task] = record['score']
        rows.append(row)
        if index % 10 == 0 or index == len(ids):
            print(json.dumps(dict(stage='scored', index=index, total=len(ids),
                                  seconds=round(time.monotonic() - started, 1))),
                  flush=True)
    all_summary = aggregate(rows)
    hard_rows = [row for row in rows if str(row['is_hard']) == '1']
    hard_summary = aggregate(hard_rows) if hard_rows else None
    baseline = json.loads(args.baseline.read_text())
    base = {row['id']: row for row in baseline['cases']}
    missing = [case_id for case_id in ids if case_id not in base]
    if missing:
        raise ValueError(f'Baseline is missing subset cases: {missing[:10]}')
    base_rows = [dict(id=case_id, sa=base[case_id]['sa'],
                      pc=base[case_id]['pc'],
                      is_hard=by_id[case_id]['is_hard']) for case_id in ids]
    base_all = aggregate(base_rows)
    base_hard_rows = [row for row in base_rows if str(row['is_hard']) == '1']
    base_hard = aggregate(base_hard_rows) if base_hard_rows else None
    pairs = []
    for row, reference in zip(rows, base_rows):
        pairs.append(dict(id=row['id'], is_hard=row['is_hard'],
                          r20it2_sa=row['sa'], r20it2_pc=row['pc'],
                          baseline_sa=reference['sa'],
                          baseline_pc=reference['pc'],
                          delta_sa=row['sa'] - reference['sa'],
                          delta_pc=row['pc'] - reference['pc']))
    paired = {}
    for metric in ('sa', 'pc'):
        wins = sum(pair[f'delta_{metric}'] > 0 for pair in pairs)
        losses = sum(pair[f'delta_{metric}'] < 0 for pair in pairs)
        paired[metric] = dict(r20it2_wins=wins,
                              ties=len(pairs) - wins - losses,
                              baseline_wins=losses)
    result = dict(
        kind='r20it2_prophy600_subset',
        generated_count=len(ids), ids=ids,
        protocol=str(args.protocol), output_root=str(args.output_root),
        evaluator=dict(code=cfg['code'], checkpoint=cfg['checkpoint'],
                       num_frames=cfg['num_frames'], seed=cfg['seed'],
                       generation=cfg['generation']),
        r20it2=dict(all=all_summary, hard=hard_summary),
        prophy_wan21_t2v_1_3b=dict(all=base_all, hard=base_hard),
        delta_r20it2_minus_baseline=dict(
            sa=all_summary['sa_mean'] - base_all['sa_mean'],
            pc=all_summary['pc_mean'] - base_all['pc_mean'],
            joint=all_summary['joint_pass_count'] - base_all['joint_pass_count']),
        paired=paired, cases=pairs,
        note=('Subset is every generated video at scoring time, not a random '
              'sample. Baseline is the official Wan2.1-T2V-1.3B ProPhy replay '
              'on the exact same case ids.'))
    save(args.output, result)
    print(json.dumps(dict(
        r20it2_all=all_summary, r20it2_hard=hard_summary,
        baseline_all=base_all, baseline_hard=base_hard,
        delta=result['delta_r20it2_minus_baseline'], paired=paired,
        output=str(args.output)), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
