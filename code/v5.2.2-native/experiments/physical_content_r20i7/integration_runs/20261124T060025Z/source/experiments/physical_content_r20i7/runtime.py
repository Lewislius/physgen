"""Device scope for an explicitly authorized IT7 job; no job creation here."""


def gpu_guard():
    import torch
    count = torch.cuda.device_count()
    name = torch.cuda.get_device_name(0) if count else 'none'
    normalized = ''.join(c for c in name.upper() if c.isalnum())
    capacity = torch.cuda.get_device_properties(0).total_memory if count else 0
    if (count != 1 or 'H100' in normalized or capacity < 80*2**30
            or not any(s in normalized for s in ('RTXPRO6000','RTX6000BLACKWELL'))):
        raise RuntimeError(f'Expected one RTX6000 96GB before loading models; received {name}')
    return name
