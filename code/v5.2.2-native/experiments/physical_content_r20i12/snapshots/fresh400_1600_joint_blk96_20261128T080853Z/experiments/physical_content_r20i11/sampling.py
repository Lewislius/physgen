"""Original full-video Euler/CFG5, sharing the exact training model."""
import torch
from experiments.physical_content_r20i9_2.physical_content.conditions import source_condition


@torch.no_grad()
def sample(model, noise, evidence, null_evidence, text, null_text, policy, *,
           video_times, target_request, tokenizer, mode='normal', progress=None):
    if model.training or mode not in model.modes:
        raise ValueError('Restore the evaluation model and use a declared condition')
    if any(str(line).strip() for line in null_evidence['relations']):
        raise ValueError('The negative CFG arm must have no physics')
    evidence, null_evidence = source_condition(evidence), source_condition(null_evidence)
    tokens = None if mode == 'off' else tokenizer(evidence)
    positive = model.prepare_content(evidence, text, video_times=video_times,
        target_request=target_request, source_tokens=tokens, mode=mode)
    negative = model.prepare_content(null_evidence, null_text, video_times=video_times,
        target_request='', mode=mode)
    result = noise.clone()
    sigma = torch.linspace(1, 0, policy['steps'] + 1, device=result.device)
    sigma = policy['shift'] * sigma / (1 + (policy['shift'] - 1) * sigma)
    for index in range(policy['steps']):
        conditional = model(result, sigma[index], positive)
        unconditional = model(result, sigma[index], negative)
        result = result + (sigma[index + 1] - sigma[index]) * (
            unconditional + policy['cfg'] * (conditional - unconditional))
        if not bool(torch.isfinite(result).all()):
            raise FloatingPointError('Nonfinite complete-video sampling state')
        if progress is not None and (index + 1) % 10 == 0:
            progress(index + 1)
    return result
