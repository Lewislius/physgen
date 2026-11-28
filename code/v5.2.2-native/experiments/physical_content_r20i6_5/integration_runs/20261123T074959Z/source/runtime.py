"""Shared device policy without importing the training/model dependencies."""
import re


def source_contract(cfg):
    # Compare the executed design, without repeatedly hashing source files.
    # Layer indices, parameter names/shapes and the full checkpoint config are
    # also checked by PhysicalModel.restore_weights.
    return dict(version=cfg['version'], backbone=cfg['paths']['wan_checkpoint'],
        model=cfg['model'], base=cfg['base'], train=cfg['train'], loss=cfg['loss'])


def gpu_guard():
    import torch
    count=torch.cuda.device_count()
    name=torch.cuda.get_device_name(0) if count else 'none'
    normalized=re.sub('[^A-Z0-9]','',name.upper())
    if count!=1 or 'H100' in normalized or not any(v in normalized for v in ('RTXPRO6000','RTX6000BLACKWELL')):
        raise RuntimeError(f'post-IT6.4 candidate requires one actual RTX6000 on blk-96g; received {name}')
    return name
