"""IT6-style unconditional training, with the user's 200+200 update budget."""
import math
import random


def condition_schedule(updates=400, accumulation=4, interface_updates=200, seed=42):
    total, boundary = updates*accumulation, interface_updates*accumulation
    count = total*.05
    if not float(count).is_integer() or not 0 <= boundary < total or count > total-boundary:
        raise ValueError('Exact 95/5 mixture must fit the joint-training phase')
    arms = ['joint']*total
    # With native LoRA frozen and physical conditions absent there is no active
    # learned path. Allocate unconditional examples where they actually train.
    for index in random.Random(seed+72525).sample(range(boundary, total), int(count)):
        arms[index] = 'joint_null'
    return tuple(arms)


def select_conditions(arm, evidence, text, null_evidence, null_text):
    if arm == 'joint':
        if not any(str(s).strip() for s in evidence['relations']):
            raise ValueError('Joint training requires the correct complete reasoning')
        return evidence, text
    if arm == 'joint_null':
        if any(str(s).strip() for s in null_evidence['relations']):
            raise ValueError('Use the existing truly empty physical condition cache')
        # null_text is the existing native empty-prompt encoding, not a zero
        # image or a zero-filled video. The full real video target is unchanged.
        return null_evidence, null_text
    raise ValueError('No text-only or reasoning-only arm is part of this candidate')


def lr_multiplier(update, *, native_lora, interface_updates=200, maximum=400,
                  physics_warmup=13, lora_warmup=25, peak_end=300, minimum=.2):
    if not 1 <= update <= maximum:
        raise ValueError('Update must be inside the declared training budget')
    local = update-interface_updates if native_lora else update
    if local <= 0:
        return 0.
    warmup = lora_warmup if native_lora else physics_warmup
    if local <= warmup:
        return local/warmup
    if update <= peak_end:
        return 1.
    fraction = (update-peak_end)/(maximum-peak_end)
    return minimum + (1-minimum)*.5*(1+math.cos(math.pi*fraction))
