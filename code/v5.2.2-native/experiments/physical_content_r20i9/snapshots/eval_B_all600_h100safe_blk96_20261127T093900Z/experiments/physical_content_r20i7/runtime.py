"""Device scope for an explicitly authorized IT7 job; no job creation here."""

RESOURCE_POOL = 'blk-96g'
MINIMUM_GIB = 90


def gpu_guard():
    import torch
    count = torch.cuda.device_count()
    name = torch.cuda.get_device_name(0) if count else 'none'
    normalized = ''.join(c for c in name.upper() if c.isalnum())
    capacity = torch.cuda.get_device_properties(0).total_memory if count else 0
    # This evaluation snapshot is allowed on the 95 GiB H100 in blk-96g
    # as well as RTX PRO 6000 Blackwell. The capacity floor still rejects
    # 80 GiB H100 variants and every other undersized device.
    allowed = ('RTXPRO6000BLACKWELL','RTX6000BLACKWELL','H100')
    if (count != 1 or capacity < MINIMUM_GIB*2**30
            or not any(s in normalized for s in allowed)):
        raise RuntimeError(f'Expected one >=90 GiB RTX6000 Blackwell or H100 '
                           f'in {RESOURCE_POOL}; received {name} ({capacity/2**30:.1f} GiB)')
    return name
