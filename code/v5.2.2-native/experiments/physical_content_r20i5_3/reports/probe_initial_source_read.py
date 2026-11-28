"""Check whether the new source read blurs actual cached words at initialization.

Only the initial selector is evaluated. Zero query/content projections make its
inputs exactly native slots/native words, so no Qwen block forward is needed.
This is an input-retention diagnostic, not a trained-video evaluation.
"""
import json
from pathlib import Path
import statistics
import sys
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bootstrap  # noqa: E402,F401
from physical_content.native_residual import NativeAnchoredContent
from physical_content.r18e_reference.evidence import resample_words
from physical_content.common import load_config


def geometry(value):
    value = value.float().reshape(-1, value.shape[-1])
    normalized = F.normalize(value, dim=-1)
    count = len(value)
    return dict(cosine=float((normalized.sum(0).square().sum()-count)/(count*(count-1))),
                specific_energy=float((value-value.mean(0)).square().sum()
                                      / value.square().sum().clamp_min(1e-12)))


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    cfg = load_config(ROOT/'configs/r20it5_3.yaml')
    width = cfg['model']['width']
    selector = SimpleNamespace(content_heads=24, local_heads=12,
                               source_query=nn.Identity(), source_key=nn.Identity(),
                               source_query_norm=nn.RMSNorm(width, eps=1e-6),
                               source_key_norm=nn.RMSNorm(width, eps=1e-6))
    interface = torch.load(cfg['paths']['interface'], map_location='cpu', weights_only=True)
    scale = interface['native_scale'].float()
    rows = []
    for case in ('VP002', 'VP004', 'VP005', 'VP009', 'VP016', 'VP025', 'VP027', 'VP038'):
        path = Path(cfg['paths']['inference_evidence'])/f'videophy40_{case}/positive.pt'
        evidence = torch.load(path, map_location='cpu', weights_only=True)
        words, word_groups = evidence['native_condition'].float(), evidence['word_groups']
        slots, groups, _ = resample_words(words, word_groups, 256)
        content = NativeAnchoredContent.select(selector, slots, words[None], groups, word_groups)
        rows.append(dict(case=case, native=geometry(slots), selected=geometry(content),
                         initial_route_loss=float((content.mean(1)-slots.mean(1)).square().mean()
                                                  /scale.square().clamp_min(1e-8)),
                         relative_content_change=float((content-slots).norm()/slots.norm()),
                         source=str(path)))
    report = dict(scope='initial selector only; eight existing fixed inputs; no training/quality claim',
                  initial_query_and_content_projections='both exactly zero', cases=rows,
                  medians={key:statistics.median(row[key] for row in rows)
                           for key in ('initial_route_loss', 'relative_content_change')},
                  geometry_medians={kind:{key:statistics.median(row[kind][key] for row in rows)
                                          for key in ('cosine', 'specific_energy')}
                                    for kind in ('native', 'selected')})
    (ROOT/'reports/initial_source_read.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({key:report[key] for key in ('medians', 'geometry_medians')}))


if __name__ == '__main__':
    main()
