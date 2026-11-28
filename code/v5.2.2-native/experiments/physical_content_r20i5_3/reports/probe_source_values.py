"""Read-only CPU audit of trained source C and the actual reader V projections.

This does not execute video-state binding, attention, sampling or score quality.
"""
import gc
import json
from pathlib import Path
import statistics
import sys

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
EXPS = ROOT.parent
SNAPSHOT = EXPS/'physical_content_r20i5/snapshots/visual_repair_v23_20261120T100002Z'
sys.path.insert(0, str(SNAPSHOT))
import bootstrap  # noqa: E402,F401
from physical_content.native_residual import NativeAnchoredContent
from physical_content.grounded_physics import unit_rms


def stats(x):
    x = x.float().reshape(-1, x.shape[-1])
    z = F.normalize(x, dim=-1)
    n = len(x)
    return dict(pair_cosine=float((z.sum(0).square().sum()-z.square().sum())/(n*(n-1))),
                centered_energy=float((x-x.mean(0)).square().sum()/x.square().sum().clamp_min(1e-12)),
                rms=float(x.square().mean().sqrt()))


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    summary_path = EXPS/'physical_content_r20i5/inference_outputs/r20it5_visual_repair400/step0400_seed42/paired_summary.json'
    ids = json.loads(summary_path.read_text())['cases']
    paths = {
        'IT3': EXPS/'physical_content_r20i3/runs/r20it3_centered_value400/step0400.pt',
        'IT5_repair_v23': EXPS/'physical_content_r20i5/runs/r20it5_visual_repair400/step0400.pt',
    }
    report = dict(scope='same fixed16 cached positive inputs; source-only values before video binding/attention',
                  limitation='Not a write/attention/sampling diagnostic; no quality claim from cosine.', models={})
    for name, path in paths.items():
        saved = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
        constants = saved['constants']
        model = NativeAnchoredContent(checkpointing=False, source_scale=constants['enhancement.source_scale']).eval()
        weights = {k.removeprefix('enhancement.'): v for k,v in saved['model'].items() if k.startswith('enhancement.')}
        weights['source_scale'] = constants['enhancement.source_scale']
        model.load_state_dict(weights, strict=True)
        rows, means = [], {}
        for case in ids:
            evidence = torch.load(Path(saved['config']['paths']['inference_evidence'])/f'videophy40_{case}/positive.pt',
                                  map_location='cpu', weights_only=True)
            words = (evidence['words'].float()-constants['condition_mean'])/constants['condition_scale']
            request = (evidence['request_words'].float()-constants['condition_mean'])/constants['condition_scale']
            content = model(words, request, evidence['native_condition'].float(), evidence['word_groups'])
            values = {key: content[key] for key in ('route','execute','native')}
            for index, depth in enumerate((0,7,14,21,28)):
                prefix = f'physical_blocks.{index}.conditioning.'
                execute = content['execute']
                source = execute+F.linear(unit_rms(execute-execute.mean(1,keepdim=True)),
                                          saved['model'][prefix+'specific_value.weight'])
                values[f'source_V_depth{depth}'] = F.linear(source, saved['model'][prefix+'value.weight'])
            rows.append(dict(case=case, metrics={key: stats(value) for key,value in values.items()}))
            for key,value in values.items():
                means.setdefault(key, []).append(value.mean(1)[0])
        median = {key:{metric:statistics.median(r['metrics'][key][metric] for r in rows)
                       for metric in ('pair_cosine','centered_energy','rms')} for key in means}
        cross = {key:stats(torch.stack(value)) for key,value in means.items()}
        report['models'][name] = dict(checkpoint=str(path), cases=rows, medians=median,
                                      between_sample_slot_means=cross)
        (ROOT/'reports/source_value_audit.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(dict(model=name, medians=median, between_sample_slot_means=cross)), flush=True)
        del model, saved, weights, content, values
        gc.collect()


if __name__ == '__main__':
    main()
