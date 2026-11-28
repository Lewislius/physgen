"""Shared paths and protocol utilities for the R20IT5 ProPhy/VideoPhy2 600-ALL / 180-HARD run."""
from pathlib import Path
import json
import os
import tempfile
import time

BASE = Path('/home/liuzhirui/Project/physGen/code/v5.2.2-native')
SOURCE = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / 'protocol.json'
REFERENCE = BASE / 'experiments/physical_content_r20i2_prophy600'
CACHE = REFERENCE / 'cache'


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
    # Use the same strict single-RTX6000 policy as IT5 training.
    import sys
    sys.path.insert(0, str(SOURCE))
    import bootstrap
    from physical_content.common import gpu_guard as strict_guard
    return strict_guard(run)
