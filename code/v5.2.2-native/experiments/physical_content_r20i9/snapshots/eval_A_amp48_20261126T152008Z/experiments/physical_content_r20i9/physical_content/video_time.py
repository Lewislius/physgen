"""Actual video seconds, progress and duration; distinct from diffusion time."""
import math
import torch

def video_time_encoding(state, grid, times):
    """IT6.4 seconds/progress/duration coordinates, separate from diffusion time."""
    frames, height, width = grid
    if tuple(times.shape) != (1, frames):
        raise ValueError('Use actual latent presentation times')
    times = times[0].to(device=state.device, dtype=torch.float32)
    if not bool(torch.isfinite(times).all()) or bool((times[1:] < times[:-1]).any()):
        raise ValueError('Presentation times must be finite and ordered')
    seconds = times-times[0]
    duration = seconds[-1]
    progress = seconds/duration if float(duration) > 0 else torch.zeros_like(seconds)
    coordinates = torch.stack((seconds, progress, torch.log1p(duration).expand_as(seconds)), -1)
    count = math.ceil(state.shape[-1]/6)
    frequency = torch.exp(torch.arange(count, device=state.device)*(-math.log(10000.)/max(1,count-1)))
    phase = 2*math.pi*coordinates[...,None]*frequency
    encoded = torch.cat((phase.sin(), phase.cos()), -1).flatten(1)[:, :state.shape[-1]]
    return encoded.repeat_interleave(height*width, dim=0)[None]
