"""Shared paths and protocol utilities for the R20IT2 ProPhy/VideoPhy2 600-ALL / 180-HARD run."""
from pathlib import Path
import json
import os
import tempfile
import time

BASE = Path('/home/liuzhirui/Project/physGen/code/v5.2.2-native')
ROOT = BASE / 'experiments/physical_content_r20i2_prophy600'
I2 = BASE / 'experiments/physical_content_r20i2'
CHECKPOINT = I2 / 'runs/r20it2_dual_branch400/step0400.pt'
PROTOCOL = ROOT / 'protocol.json'
CACHE = ROOT / 'cache'
OUTPUT = ROOT / 'outputs/r20it2_prophy600'
NULL_EVIDENCE = (BASE / 'experiments/physical_content_r20f/preparation/'
                 'full_reasoning_cache/inference/videophy40_VP002/negative.pt')
T2V_DURATION = 80 / 24


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode='w', encoding='utf-8', dir=path.parent,
        prefix=f'.{path.name}.', suffix='.tmp', delete=False)
    tmp = Path(handle.name)
    try:
        with handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write('\n')
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def save_torch(value, path):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f'.{path.name}.', suffix='.tmp', delete=False)
    tmp = Path(handle.name)
    handle.close()
    try:
        torch.save(value, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def plan(path=None):
    return read(PROTOCOL if path is None else path)


def case_seed(seed, index):
    return (int(seed) + int(index)) % (2**63 - 1)


def aggregate(rows):
    n = len(rows)
    if not n:
        raise ValueError('No scores')
    if any(r[k] not in range(6) for r in rows for k in ('sa', 'pc')):
        raise ValueError('Expected evaluator scores in 0..5')
    sa_count = sum(r['sa'] >= 4 for r in rows)
    pc_count = sum(r['pc'] >= 4 for r in rows)
    joint = sum(r['sa'] >= 4 and r['pc'] >= 4 for r in rows)
    return dict(count=n, sa_mean=sum(r['sa'] for r in rows) / n,
                pc_mean=sum(r['pc'] for r in rows) / n,
                sa_pass_count=sa_count, sa_pass_rate=sa_count / n,
                pc_pass_count=pc_count, pc_pass_rate=pc_count / n,
                joint_pass_count=joint, joint_pass_rate=joint / n)


def matched_rows(rows, cases):
    index = {row['id']: row for row in rows}
    if len(index) != len(rows):
        raise ValueError('Duplicate scores found in the comparison')
    matched = [index[case['id']] for case in cases]
    for row, case in zip(matched, cases, strict=True):
        if (row['caption'], str(row['is_hard']), row['source_case']) != (
                case['caption'], str(case['is_hard']), case['source_id']):
            raise ValueError(f'Mismatched caption or case metadata for {row["id"]}')
    return matched


def matched_summaries(rows):
    hard = [row for row in rows if str(row['is_hard']) == '1']
    return dict(matched=aggregate(rows), hard=aggregate(hard) if hard else None)


def physvid_score(raw):
    """Official VideoPhy2 AutoEval parser with its documented zero fallback."""
    text = raw.lower().strip()
    numbers = dict(zip(('zero', 'one', 'two', 'three', 'four', 'five'), range(6)))
    numbers.update({str(i): i for i in range(6)})
    for key, value in numbers.items():
        if key in text:
            return value
    digits = ''.join(c for c in text if c.isdigit())
    return int(digits) if digits and int(digits) in numbers.values() else 0


def gpu_guard(run):
    """One 48/80 GB amp-class GPU; H100 is never accepted."""
    import torch
    count = torch.cuda.device_count()
    name = torch.cuda.get_device_name(0) if count else 'NONE'
    total = torch.cuda.get_device_properties(0).total_memory if count else 0
    compact = ''.join(c for c in name.upper() if c.isalnum())
    accepted = count == 1 and 'H100' not in compact and any(
        token in compact for token in
        ('A6000', 'A100', 'A800', 'L40S', 'RTX4090', 'RTX3090',
         'RTXPRO6000', 'RTX6000BLACKWELL'))
    record = dict(kind='gpu_policy', actual=name, visible_count=count,
                  accepted=accepted, total_memory_bytes=total,
                  resource_pool=os.getenv('GPU_POLICY', 'amp-48g'),
                  experiment_id=os.getenv('DET_EXPERIMENT_ID'), time=time.time())
    save(Path(run) / 'gpu.json', record)
    print(json.dumps(record), flush=True)
    if not accepted:
        raise SystemExit(86)
    return record
