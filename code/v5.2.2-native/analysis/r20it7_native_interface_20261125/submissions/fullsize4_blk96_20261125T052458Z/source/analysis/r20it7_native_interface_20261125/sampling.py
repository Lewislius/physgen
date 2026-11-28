"""The existing IT6 two-pass CFG, with this candidate's explicit controls."""
import torch
from experiments.physical_content_r20i7.sampling import swap_reasoning


@torch.no_grad()
def sample(model, noise, evidence, null_evidence, text, null_text, policy, *, video_times,
           mode='normal', progress=None):
    if mode not in ('normal', 'off', 'source_mean_values'):
        raise ValueError('A reasoning swap changes the source input, not the sampler')
    if any(str(s).strip() for s in null_evidence['relations']):
        raise ValueError('Two-pass CFG requires empty text and empty physical conditions')
    positive = model.prepare_content(evidence, text, video_times=video_times)
    negative = model.prepare_content(null_evidence, null_text, video_times=video_times)
    if negative['memory'] is not None:
        raise ValueError('A physical source leaked into the unconditional branch')
    state = noise.clone()
    grid = torch.linspace(1, 0, policy['steps']+1, device=state.device)
    grid = policy['shift']*grid/(1+(policy['shift']-1)*grid)
    for index in range(policy['steps']):
        conditional = model(state, grid[index], positive, mode=mode)
        unconditional = model(state, grid[index], negative, mode=mode)
        velocity = unconditional+policy['cfg']*(conditional-unconditional)
        state = state+(grid[index+1]-grid[index])*velocity
        if progress is not None and (index+1)%10==0:
            progress(index+1)
    return state
