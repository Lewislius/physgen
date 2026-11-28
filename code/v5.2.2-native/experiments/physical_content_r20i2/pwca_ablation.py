"""Same-checkpoint PWCA-off ablation helpers for R20IT2.

The only learned path from ``read_word`` into physical self-attention is

    query = query + word_query_update(read_word)
    key   = key   + word_key_update(read_word)

so zeroing those two projection weights in a copy of the checkpoint is a
clean PWCA-off intervention: the R20FT C branch, the native Wan path, the
video LoRA, and every other physical parameter remain unchanged.
"""
from pathlib import Path
import json
import os
import time

import torch

from physical_content.common import atomic_json


TARGETS = (
    'word_query_update.weight',
    'word_key_update.weight',
)


def disable_pwca_updates(model):
    """Zero the only PWCA path into physical Q/K and return audit records."""
    if not hasattr(model, 'physical_blocks'):
        raise ValueError('Model has no physical_blocks')
    records = {}
    for index, block in enumerate(model.physical_blocks):
        for name in TARGETS:
            field = name.split('.')[0]
            module = getattr(block, field)
            weight = module.weight
            key = f'physical_blocks.{index}.{name}'
            record = dict(
                numel=int(weight.numel()),
                nonzero_before_zero=int(torch.count_nonzero(weight).item()),
                absmax_before_zero=float(weight.detach().abs().max().item()),
            )
            with torch.no_grad():
                weight.zero_()
                if getattr(module, 'bias', None) is not None:
                    module.bias.zero_()
            record['nonzero_after_zero'] = int(torch.count_nonzero(weight).item())
            if record['nonzero_after_zero'] != 0:
                raise RuntimeError(f'PWCA update did not zero: {key}')
            records[key] = record
    return records


def gpu_guard_ada(folder):
    """Accept one 48 GB-class ada-48g GPU; reject H100 and anything else."""
    count = torch.cuda.device_count()
    name = torch.cuda.get_device_name(0) if count else 'NONE'
    total = torch.cuda.get_device_properties(0).total_memory if count else 0
    compact = ''.join(char for char in name.upper() if char.isalnum())
    accepted = (
        count == 1
        and 'H100' not in compact
        and total >= 44 * 1024 ** 3
        and any(token in compact for token in ('L40S', 'RTX4090', 'RTX6000ADA'))
    )
    record = dict(
        kind='gpu_policy', actual=name, visible_count=count,
        total_memory_bytes=total, accepted=accepted, resource_pool='ada-48g',
        experiment_id=os.getenv('DET_EXPERIMENT_ID'), time=time.time(),
    )
    atomic_json(record, Path(folder) / 'gpu.json')
    print(json.dumps(record), flush=True)
    if not accepted:
        raise SystemExit(86)
    return record
