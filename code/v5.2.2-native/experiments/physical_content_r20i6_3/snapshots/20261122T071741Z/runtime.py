"""Shared device policy without importing the training/model dependencies."""
import re


def gpu_guard():
    import torch
    count=torch.cuda.device_count()
    name=torch.cuda.get_device_name(0) if count else 'none'
    normalized=re.sub('[^A-Z0-9]','',name.upper())
    if count!=1 or 'H100' in normalized or not any(v in normalized for v in ('RTXPRO6000','RTX6000BLACKWELL')):
        raise RuntimeError(f'IT6.3 requires one actual RTX6000 on blk-96g; received {name}')
    return name
