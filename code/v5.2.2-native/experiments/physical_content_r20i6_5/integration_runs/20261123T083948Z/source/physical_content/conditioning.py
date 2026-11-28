"""Training mixture: caption is always present; only physics may be dropped."""
import math
import random


def condition_arm(train_cfg, draw):
    probabilities = train_cfg['condition_probabilities']
    if set(probabilities) != {'joint', 'text_only'}:
        raise ValueError('post-IT6.4 candidate training uses joint and text-only conditions')
    values = [float(probabilities[key]) for key in ('joint', 'text_only')]
    if (not all(math.isfinite(p) and 0 <= p <= 1 for p in values)
            or not math.isclose(sum(values), 1., abs_tol=1e-9)):
        raise ValueError('Training condition probabilities must sum to one')
    if not 0 <= float(draw) < 1:
        raise ValueError('Condition draw must be in [0, 1)')
    # Keep the existing per-cursor random draw, changing what its dropped arm
    # means. The video/noise/sigma/sample order is unaffected by this policy.
    return 'text_only' if float(draw) < values[1] else 'joint'


def condition_schedule(train_cfg):
    """Exact overall mixture with text-only examples in the joint phase.

    In the interface-only phase, text-only input bypasses every trainable
    physical module. Such a microbatch would spend compute without learning.
    """
    condition_arm(train_cfg, 0.)
    total=train_cfg['max_updates']*train_cfg['gradient_accumulation']
    physical_only=train_cfg['interface_updates']*train_cfg['gradient_accumulation']
    expected=total*train_cfg['condition_probabilities']['text_only']
    if not float(expected).is_integer() or expected>total-physical_only:
        raise ValueError('Declared condition ratio cannot be realized in the joint phase')
    arms=['joint']*total
    selected=random.Random(train_cfg['seed']+6505).sample(range(physical_only,total),int(expected))
    for index in selected:arms[index]='text_only'
    return tuple(arms)


def training_inputs(teacher, sample, arm):
    if arm not in ('joint', 'text_only'):
        raise ValueError(f'Unsupported training condition: {arm}')
    evidence = teacher.input(sample, drop=arm == 'text_only')
    present = any(str(s).strip() for s in evidence.get('relations', []))
    if present != (arm == 'joint'):
        raise ValueError('Cached physical condition disagrees with its training arm')
    return evidence, sample['text']
