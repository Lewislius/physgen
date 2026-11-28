"""Two-pass joint CFG. Research entry, not used by existing evaluations."""
import torch


def relation_noise_for(video_noise, channels, seed):
    # Never draw this from the global/video RNG: a new modality must not change
    # the existing seed's initial video latent.
    generator = torch.Generator(device=video_noise.device).manual_seed(int(seed)+1000003)
    return torch.randn((video_noise.shape[0], channels, *video_noise.shape[2:]),
        device=video_noise.device, dtype=torch.float32, generator=generator)


@torch.no_grad()
def sample_joint(model, video_noise, relation_noise, evidence, null_evidence,
                 text, null_text, policy, *, video_times, relation_valid,
                 mode='normal', progress=None):
    if any(str(s).strip() for s in null_evidence['relations']):
        raise ValueError('Two-pass unconditional CFG requires empty reasoning')
    if policy['steps'] <= 0 or policy['shift'] <= 0:
        raise ValueError('Invalid existing sampler policy')
    positive = model.prepare_content(evidence, text, video_times=video_times, mode=mode)
    negative = model.prepare_content(null_evidence, null_text, video_times=video_times, mode=mode)
    video = video_noise.float().clone()
    relation = relation_noise.float().masked_fill(~relation_valid, 0)
    grid = torch.linspace(1, 0, policy['steps']+1, device=video.device)
    grid = policy['shift']*grid/(1+(policy['shift']-1)*grid)
    for step in range(policy['steps']):
        vp, rp = model(video, relation, grid[step], positive, relation_valid=relation_valid)
        vn, rn = model(video, relation, grid[step], negative, relation_valid=relation_valid)
        dt = grid[step+1]-grid[step]
        video = video+dt*(vn+policy['cfg']*(vp-vn))
        relation = (relation+dt*(rn+policy['cfg']*(rp-rn))).masked_fill(~relation_valid, 0)
        if progress is not None and (step+1) % 10 == 0:
            progress(step+1)
    # Only `video` is a native VAE latent. The caller must not concatenate these
    # outputs and send the relation channels into the decoder.
    return video, relation
