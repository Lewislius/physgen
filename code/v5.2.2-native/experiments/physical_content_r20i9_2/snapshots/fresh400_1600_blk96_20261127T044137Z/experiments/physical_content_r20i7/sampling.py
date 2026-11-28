"""IT6 two-pass CFG, with explicit IT7 controls and full-video inputs."""
import torch


def swap_reasoning(original, donor):
    """Replace the complete cached physical source, retaining the target caption.

    Donor word features also retain their original donor-request encoding
    context. This control does not hold Qwen's encoding context fixed.
    """
    result = dict(original)
    for name in ('relations','words','native_condition','word_positions','word_groups','word_strings'):
        result[name] = donor[name]
    if 'analysis' in donor:
        result['analysis'] = donor['analysis']
    else:
        result.pop('analysis',None)
    result['reasoning_source_sample'] = donor.get('reasoning_source_sample',donor.get('sample'))
    return result


@torch.no_grad()
def sample(model,noise,evidence,null_evidence,text,null_text,policy,*,video_times,
           mode='normal',progress=None):
    if mode not in ('normal','off','source_mean_values'):
        raise ValueError('Swapped reasoning is an input intervention; Qwen-value-off now duplicates off')
    if any(str(s).strip() for s in null_evidence['relations']):
        raise ValueError('The unconditional prediction must have no physical source')
    positive = model.prepare_content(evidence,text,video_times=video_times)
    if mode == 'source_mean_values' and positive['memory'] is not None:
        keys,values=positive['memory']
        positive=dict(positive,memory=(keys,tuple(value.mean(1,keepdim=True).expand_as(value)
                                                for value in values)))
    negative = model.prepare_content(null_evidence,null_text,video_times=video_times)
    execute_mode = 'off' if mode == 'off' else 'normal'
    x = noise.clone()
    grid = torch.linspace(1,0,policy['steps']+1,device=x.device)
    grid = policy['shift']*grid/(1+(policy['shift']-1)*grid)
    for index in range(policy['steps']):
        conditional = model(x,grid[index],positive,mode=execute_mode)
        unconditional = model(x,grid[index],negative,mode=execute_mode)
        velocity = unconditional+policy['cfg']*(conditional-unconditional)
        x = x+(grid[index+1]-grid[index])*velocity
        if progress is not None and (index+1)%10 == 0:
            progress(index+1)
    return x
