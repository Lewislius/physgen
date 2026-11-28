"""Identify the allocated device, independently of CUDA's renumbered index."""
import json
from pathlib import Path
from uuid import UUID

POLICY = Path(__file__).with_name('blk_device_policy.json')


def normalize_uuid(value):
    try:
        if isinstance(value, bytes):
            return str(UUID(bytes=value))
        return str(UUID(str(value or '').strip().lower().removeprefix('gpu-')))
    except (ValueError, TypeError, AttributeError):
        return ''


def read_policy():
    return json.loads(POLICY.read_text())


def assess_device(name, uuid, count=1, policy=None):
    policy = read_policy() if policy is None else policy
    blocked = {normalize_uuid(item['uuid']) for item in policy['excluded_gpus']}
    reasons = []
    if count != policy['require_allocated_devices']:
        reasons.append('expected_one_allocated_gpu')
    if not normalize_uuid(uuid):
        reasons.append('device_uuid_missing')
    if normalize_uuid(uuid) in blocked:
        reasons.append('recorded_repeated_interruptions')
    if any(fragment.lower() in name.lower() for fragment in policy['reject_name_fragments']):
        reasons.append('excluded_gpu_model')
    if not all(fragment.lower() in name.lower() for fragment in policy['required_name_fragments']):
        reasons.append('not_rtx6000_blackwell')
    return dict(accepted=not reasons, reasons=reasons, gpu=name,
                gpu_uuid=normalize_uuid(uuid), devices=count, model_loaded=False,
                wrong_h100='H100' in name.upper(), excluded_device=normalize_uuid(uuid) in blocked)


def require_training_device(report_path):
    """Run before loading foundations; inspect only allocated CUDA devices."""
    import torch
    count = torch.cuda.device_count()
    props = torch.cuda.get_device_properties(0) if count else None
    record = assess_device(props.name if props else '',
                           getattr(props, 'uuid', '') if props else '', count)
    path = Path(report_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
    if not record['accepted']:
        raise RuntimeError('Allocated GPU rejected before model loading: ' + ', '.join(record['reasons']))
    return record
