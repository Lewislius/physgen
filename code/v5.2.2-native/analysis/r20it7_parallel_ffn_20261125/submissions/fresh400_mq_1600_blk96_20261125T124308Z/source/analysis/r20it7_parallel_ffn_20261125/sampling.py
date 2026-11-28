"""IT6/IT7 two-pass CFG, complete video and one-time query condition preparation."""
import torch


def swap_reasoning(original, donor):
    from experiments.physical_content_r20i7.sampling import swap_reasoning as existing_swap
    result = existing_swap(original, donor)
    result['reasoning_encoding_caption'] = donor['caption']
    result['reasoning_encoding_duration'] = donor['duration']
    return result


@torch.no_grad()
def sample(model, noise, evidence, null_evidence, text, null_text, policy, *,
           video_times, prefixes, mode='normal', progress=None):
    if mode not in model.modes or any(str(s).strip() for s in null_evidence['relations']):
        raise ValueError('Use an explicit mode and truly absent null physics')
    prefix = prefixes(evidence) if mode not in ('off','metaquery_off') else None
    positive = model.prepare_content(evidence, text, video_times=video_times, prefix_ids=prefix, mode=mode)
    negative = model.prepare_content(null_evidence, null_text, video_times=video_times, mode=mode)
    x = noise.clone()
    sigma = torch.linspace(1, 0, policy['steps']+1, device=x.device)
    sigma = policy['shift']*sigma/(1+(policy['shift']-1)*sigma)
    for index in range(policy['steps']):
        conditional = model(x, sigma[index], positive)
        unconditional = model(x, sigma[index], negative)
        velocity = unconditional+policy['cfg']*(conditional-unconditional)
        x = x+(sigma[index+1]-sigma[index])*velocity
        if progress is not None and (index+1)%10 == 0:
            progress(index+1)
    return x
