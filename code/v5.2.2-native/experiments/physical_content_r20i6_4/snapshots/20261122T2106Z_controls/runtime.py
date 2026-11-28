"""Shared device policy without importing the training/model dependencies."""
import re
import hashlib
import json
from pathlib import Path


def source_contract(cfg):
    root = Path(__file__).resolve().parent
    files = sorted([*root.glob('*.py'), *(root/'physical_content').glob('*.py')])
    code = {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    return dict(version=cfg['version'],
        config_sha256=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest(),
        files=code)


def gpu_guard():
    import torch
    count=torch.cuda.device_count()
    name=torch.cuda.get_device_name(0) if count else 'none'
    normalized=re.sub('[^A-Z0-9]','',name.upper())
    if count!=1 or 'H100' in normalized or not any(v in normalized for v in ('RTXPRO6000','RTX6000BLACKWELL')):
        raise RuntimeError(f'IT6.4 requires one actual RTX6000 on blk-96g; received {name}')
    return name
