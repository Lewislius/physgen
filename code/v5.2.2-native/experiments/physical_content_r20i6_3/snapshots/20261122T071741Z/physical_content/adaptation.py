"""Independent noise schedules and refinement on the unpacked VAE grid."""
import torch
from torch import nn
from torch.nn import functional as F


class NoiseSchedule(nn.Module):
    """Per-module strength, initially one; no shared depth or constant scale.

    Centered linear/quadratic bases can distinguish the middle of denoising
    from its ends. Sigma is diffusion noise, NOT frame time or event progress.
    """
    def __init__(self):
        super().__init__()
        self.coefficients = nn.Parameter(torch.zeros(2))

    def forward(self, sigma):
        if sigma.numel() != 1:
            raise ValueError('The whole video must use one diffusion sigma')
        s = sigma.float().reshape(())
        basis = torch.stack((2*s-1, 6*s.square()-6*s+1))
        return 1 + (self.coefficients*basis).sum()


class LatentDetailHead(nn.Module):
    """Spatial refinement AFTER unpatchify, not a claimed high-pass operator.

    It also trains on text-only/null arms: generic image corrections need not
    be carried by the physical branch. No frame-pooled physical state is added.
    The 48->128 expansion operates in output/VAE space, not the 3072-wide path.
    """
    def __init__(self, channels, hidden=128, alpha_init=.1):
        super().__init__()
        self.channels = channels
        self.conv1 = nn.Conv3d(channels, hidden, (1,3,3), padding=(0,1,1),
                              padding_mode='replicate', bias=False)
        self.conv2 = nn.Conv3d(hidden, hidden, (1,3,3), padding=(0,1,1),
                              padding_mode='replicate', bias=False)
        self.out = nn.Conv3d(hidden, channels, (1,3,3), padding=(0,1,1),
                            padding_mode='replicate', bias=False)
        nn.init.zeros_(self.out.weight)
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))
        self.schedule = NoiseSchedule()

    def forward(self, velocity, sigma, *, schedule_off=False):
        if velocity.ndim != 5 or velocity.shape[1] != self.channels:
            raise ValueError('Detail refinement requires unpacked [B,C,T,H,W] latent')
        value = self.out(F.silu(self.conv2(F.silu(self.conv1(velocity)))))
        strength = 1. if schedule_off else self.schedule(sigma)
        return velocity + self.alpha*strength*value
