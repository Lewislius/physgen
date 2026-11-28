"""Official VideoPhy2 AutoEval on the ProPhy 600-ALL / 180-HARD prompt list.

This is the same evaluator code and checkpoint used by the local ProPhy replay:
VideoPhy2 AutoEval, 32 frames, SA/PC integer 1-5, pass>=4, Joint=SA>=4 and
PC>=4.  Scores are written under outputs/<model.name>/.
"""
from pathlib import Path
import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, aggregate, gpu_guard, physvid_score, plan, save


def ready_cases(cases, out, partial, wait_for_videos):
    pending = list(cases)
    while pending:
        unavailable = []
        for case in pending:
            folder = out / 'cases' / case['id']
            if (folder / 'video.json').is_file() and (folder / 'video.mp4').is_file():
                yield case, folder
            elif wait_for_videos:
                unavailable.append(case)
            elif not partial:
                raise ValueError('Missing declared video ' + case['id'])
        if unavailable:
            print(json.dumps(dict(stage='waiting_for_videos',
                                  remaining=len(unavailable))), flush=True)
            time.sleep(30)
        pending = unavailable


def main(argv=None, *, protocol=None, root=ROOT):
    p = argparse.ArgumentParser()
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--partial', action='store_true')
    modes.add_argument('--wait-for-videos', action='store_true')
    p.add_argument('--protocol', type=Path, default=ROOT / 'protocol.json')
    args = p.parse_args(argv)
    protocol = plan(args.protocol) if protocol is None else protocol
    root = Path(protocol['workspace'])
    spec = protocol['model']
    cfg = protocol['evaluation']
    gpu_guard(root / 'jobs' / os.getenv('DET_EXPERIMENT_ID', 'local'))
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

    out = Path(protocol['output'])
    rows = []
    for case, folder in ready_cases(protocol['cases'], out,
                                    args.partial, args.wait_for_videos):
        provenance = json.loads((folder/'video.json').read_text())
        if (provenance.get('model') != spec or provenance.get('caption') != case['caption']
                or provenance.get('sampling') != protocol['sampling']):
            raise ValueError('Video provenance differs from this IT5 benchmark: '+case['id'])
        row = dict(id=case['id'], caption=case['caption'],
                   is_hard=case['is_hard'], source_case=case['source_id'])
        for task in ('sa', 'pc'):
            path = folder / (task + '.json')
            if path.exists():
                record = json.loads(path.read_text())
                if record.get('evaluator') != cfg:
                    raise ValueError('Cached score uses a different evaluator: '+case['id'])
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
                record = dict(task=task, raw=raw,
                              score=physvid_score(raw), case=case['id'],
                              evaluator=cfg)
                save(path, record)
            row[task] = record['score']
        rows.append(row)
        print(json.dumps(row), flush=True)

    order = {case['id']: index for index, case in enumerate(protocol['cases'])}
    rows.sort(key=lambda row: order[row['id']])
    if not rows:
        raise ValueError('No generated videos are available to score')
    if not args.partial and (len(rows) != 600 or len({r['id'] for r in rows}) != 600):
        raise ValueError('Incomplete or duplicated ALL600 result')
    all_summary = aggregate(rows)
    hard_rows = [r for r in rows if str(r['is_hard']) == '1']
    if not args.partial and len(hard_rows) != 180:
        raise ValueError('HARD180 subset is incomplete')
    hard_summary = aggregate(hard_rows) if hard_rows else None
    result = dict(summary=all_summary, hard=hard_summary, cases=rows,
                  scope=protocol['scope'], model=spec,
                  definitions=dict(sa='SA>=4', pc='PC>=4',
                                   joint='SA>=4 and PC>=4', threshold=4),
                  prompt_source=protocol['source'])
    save(out / 'scores.json', result)
    with (out / 'scores.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save(root / 'summary.json', result)
    print(json.dumps(dict(stage='completed', summary=all_summary,
                          hard=hard_summary)), flush=True)


if __name__ == '__main__':
    main()
