"""Existing two-pass CFG5, one video state, no physics-strength search."""
import torch


@torch.no_grad()
def sample(model, noise, evidence, null_evidence, text, null_text, policy, *,
           video_times, mode='normal', progress=None):
    if any(str(s).strip() for s in null_evidence['relations']):
        raise ValueError('The negative CFG arm must have empty reasoning')
    positive = model.prepare_content(evidence, text, video_times=video_times, mode=mode)
    negative = model.prepare_content(null_evidence, null_text, video_times=video_times)
    if negative['contexts'] is not None:
        raise ValueError('Reasoning leaked into the unconditional arm')
    state = noise.clone()
    levels = torch.linspace(1, 0, int(policy['steps'])+1, device=state.device)
    levels = policy['shift']*levels/(1+(policy['shift']-1)*levels)
    for step in range(int(policy['steps'])):
        conditional = model(state, levels[step], positive)
        unconditional = model(state, levels[step], negative)
        velocity = unconditional+policy['cfg']*(conditional-unconditional)
        state = state+(levels[step+1]-levels[step])*velocity
        if progress is not None and (step+1)%10 == 0:
            progress(step+1)
    return state
