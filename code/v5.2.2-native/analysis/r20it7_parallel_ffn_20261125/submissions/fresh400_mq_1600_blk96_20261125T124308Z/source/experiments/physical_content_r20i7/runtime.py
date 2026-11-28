"""Device scope for an explicitly authorized IT7 job; no job creation here."""

RESOURCE_POOL = 'blk-96g'
MINIMUM_GIB = 90


def gpu_guard():
    import torch
    count = torch.cuda.device_count()
    name = torch.cuda.get_device_name(0) if count else 'none'
    normalized = ''.join(c for c in name.upper() if c.isalnum())
    capacity = torch.cuda.get_device_properties(0).total_memory if count else 0
    allowed = ('RTXPRO6000BLACKWELL','RTX6000BLACKWELL')
    if (count != 1 or 'H100' in normalized or capacity < MINIMUM_GIB*2**30
            or not any(s in normalized for s in allowed)):
        raise RuntimeError(f'Expected one RTX6000 Blackwell with at least {MINIMUM_GIB} GiB '
                           f'in {RESOURCE_POOL}; received {name} ({capacity/2**30:.1f} GiB)')
    return name
