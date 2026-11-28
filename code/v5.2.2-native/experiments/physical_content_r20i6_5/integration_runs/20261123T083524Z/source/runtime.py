"""Shared device policy without importing the training/model dependencies."""
import re
import os


def source_contract(cfg):
    # Compare the executed design, without repeatedly hashing source files.
    # Layer indices, parameter names/shapes and the full checkpoint config are
    # also checked by PhysicalModel.restore_weights.
    return dict(version=cfg['version'], backbone=cfg['paths']['wan_checkpoint'],
        model=cfg['model'], base=cfg['base'], train=cfg['train'], loss=cfg['loss'],
        attention_backend=cfg['runtime']['wan_flash_attn_version'])


def attention_backend_guard(cfg):
    expected = cfg['runtime']['wan_flash_attn_version']
    actual = os.environ.get('WAN_FLASH_ATTN_FORCE_VERSION')
    if actual != expected:
        raise RuntimeError(f'WAN_FLASH_ATTN_FORCE_VERSION must be {expected}; received {actual}')


def gpu_guard():
    import torch
    count=torch.cuda.device_count()
    name=torch.cuda.get_device_name(0) if count else 'none'
    normalized=re.sub('[^A-Z0-9]','',name.upper())
    policy=os.environ.get('GPU_POLICY','rtx6000')
    allowed={
        'rtx6000':('RTXPRO6000','RTX6000BLACKWELL'),
        'a6000_48g':('RTXA6000','RTX6000ADA'),
    }
    if policy not in allowed:
        raise ValueError(f'Unknown GPU policy: {policy}')
    capacity=torch.cuda.get_device_properties(0).total_memory if count else 0
    minimum=44 if policy=='a6000_48g' else 80
    if (count!=1 or 'H100' in normalized or
            not any(v in normalized for v in allowed[policy]) or capacity<minimum*2**30):
        raise RuntimeError(f'Expected one {policy} GPU with at least {minimum} GiB; received {name} ({capacity/2**30:.1f} GiB)')
    return name
