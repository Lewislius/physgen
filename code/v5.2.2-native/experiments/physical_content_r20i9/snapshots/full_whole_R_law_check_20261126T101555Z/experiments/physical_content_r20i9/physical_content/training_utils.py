"""Existing condition counts, learning-rate schedule and resume-log handling."""
import json
import math
import random
import time


def condition_schedule(train):
    arms = []
    for stage, count in enumerate((train['phase_boundary'], train['max_updates']-train['phase_boundary'])):
        size = count*train['gradient_accumulation']
        null_count = size*train['condition_probabilities']['joint_null']
        if not float(null_count).is_integer():
            raise ValueError('The declared condition count must fit each 200-update phase')
        part = ['joint_null']*int(null_count)+['joint']*(size-int(null_count))
        random.Random(train['seed']+112530+stage).shuffle(part)
        arms.extend(part)
    return tuple(arms)


def lr_multiplier(train, update):
    if not 1 <= update <= train['max_updates']:
        raise ValueError('Optimizer update is outside the declared budget')
    if update <= train['warmup_updates']:
        return update/train['warmup_updates']
    if update <= train['phase_boundary']:
        return 1.
    fraction = (update-train['phase_boundary'])/(train['max_updates']-train['phase_boundary'])
    minimum = train['minimum_lr_ratio']
    return minimum+(1-minimum)*.5*(1+math.cos(math.pi*fraction))


def reconcile_log(run, update):
    path = run/'train.jsonl'
    if not path.exists():
        return
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if any(row['update'] > update for row in rows):
        archive = run/f'train_before_resume_{time.time_ns()}.jsonl'
        path.replace(archive)
        with path.open('w') as stream:
            for row in rows:
                if row['update'] <= update:
                    stream.write(json.dumps(row, ensure_ascii=False)+'\n')
