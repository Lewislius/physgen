"""Exact condition coverage without changing the unique video sequence."""
import math
import random


def condition_schedule(train):
    probabilities = train['condition_probabilities']
    if (set(probabilities) != {'joint', 'reasoning_only', 'joint_null'}
            or any(not math.isfinite(p) or p < 0 for p in probabilities.values())
            or not math.isclose(sum(probabilities.values()), 1., abs_tol=1e-12)):
        raise ValueError('Declare full, reasoning-only and matching CFG-null conditions')
    if train['unique_samples'] != train['max_updates'] * train['gradient_accumulation']:
        raise ValueError('The existing video sequence is used exactly once')
    arms = []
    phases = (train['phase_boundary'], train['max_updates'] - train['phase_boundary'])
    for phase, updates in enumerate(phases):
        size = updates * train['gradient_accumulation']
        counts = {key: size * probabilities[key]
                  for key in ('joint', 'reasoning_only', 'joint_null')}
        if not all(float(n).is_integer() for n in counts.values()):
            raise ValueError('Each phase must have exact declared condition counts')
        part = [key for key, n in counts.items() for _ in range(int(n))]
        if len(part) != size:
            raise ValueError('Incomplete phase condition schedule')
        random.Random(train['seed'] + 1128110 + phase).shuffle(part)
        arms.extend(part)
    return tuple(arms)


def condition_inputs(arm, sample, evidence, null_text):
    """Only joint-null drops R; reasoning-only really removes native caption."""
    if arm not in ('joint', 'reasoning_only', 'joint_null'):
        raise ValueError('Unknown training condition')
    source = evidence.input(sample, drop=arm == 'joint_null')
    text = sample['text'] if arm == 'joint' else null_text
    request = sample['caption'] if arm == 'joint' else ''
    return source, text, request
