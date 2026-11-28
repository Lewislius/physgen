"""Unchanged IT6 two-pass CFG with a single complete-source preparation."""
import torch

from experiments.physical_content_r20i9.physical_content.conditions import source_condition


@torch.no_grad()
def sample(model, noise, evidence, null_evidence, text, null_text, policy, *,
           video_times, target_request, tokenizer, mode='normal', progress=None):
    if model.training:
        raise ValueError('Use the explicitly restored evaluation model')
    if mode not in model.modes or any(str(line).strip() for line in null_evidence['relations']):
        raise ValueError('Use a declared source mode and absent null physics')
    evidence, null_evidence = source_condition(evidence), source_condition(null_evidence)
    seconds = float(video_times[0,-1]-video_times[0,0])
    source_tokens = (None if mode == 'off' else tokenizer(evidence,
        target_request=target_request,presentation_seconds=seconds))
    foundation = getattr(getattr(model, 'extractor', None), 'foundation', None)
    if foundation is not None and mode != 'off':
        foundation.to(noise.device)
    positive = model.prepare_content(evidence,text,video_times=video_times,
        target_request=target_request,source_tokens=source_tokens,mode=mode)
    negative = model.prepare_content(null_evidence,null_text,video_times=video_times,
                                     target_request='',mode=mode)
    # Original frozen Qwen is used only to prepare the source, never
    # during the denoising loop. Move those unchanged weights to CPU.
    if foundation is not None:
        foundation.to('cpu')
        if noise.is_cuda:
            torch.cuda.empty_cache()
    result = noise.clone()
    sigma = torch.linspace(1,0,policy['steps']+1,device=result.device)
    sigma = policy['shift']*sigma/(1+(policy['shift']-1)*sigma)
    for index in range(policy['steps']):
        conditional = model(result,sigma[index],positive)
        unconditional = model(result,sigma[index],negative)
        velocity = unconditional+policy['cfg']*(conditional-unconditional)
        result = result+(sigma[index+1]-sigma[index])*velocity
        if progress is not None and (index+1)%10 == 0:
            progress(index+1)
    return result
