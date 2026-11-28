"""Unchanged whole-video Wan path with independent same-depth physical sites."""
import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .lora import FrozenBaseLoRALinear
from .video_time import video_time_encoding
from .parallel_ffn import ParallelPhysicalFFN, native_and_physical_ffn
from .physics_reading import PhysicalReadingModule


def install_native_lora(wan, rank):
    if rank < 1:
        raise ValueError('Native visual LoRA needs a positive rank')
    targets = []
    for depth, block in enumerate(wan.blocks):
        for name in ('q', 'k', 'v', 'o'):
            base = getattr(block.self_attn, name)
            if not isinstance(base, nn.Linear):
                raise TypeError('Initialize each official projection exactly once')
            setattr(block.self_attn, name, FrozenBaseLoRALinear(base, rank, rank))
            targets.append(f'blocks.{depth}.self_attn.{name}')
        for index in (0, 2):
            base = block.ffn[index]
            if not isinstance(base, nn.Linear):
                raise TypeError('Copy physical FFNs before native LoRA installation')
            block.ffn[index] = FrozenBaseLoRALinear(base, rank, rank)
            targets.append(f'blocks.{depth}.ffn.{index}')
    return tuple(targets)


class PhysicalSite(nn.Module):
    def __init__(self, native, source_width):
        super().__init__()
        self.reader = PhysicalReadingModule(native, source_width)
        self.ffn = ParallelPhysicalFFN(native)

    def forward(self, native, state, modulation, lengths, grid, freqs, context,
                word_addresses, physical_content, native_words, video_times, mode):
        shift, scale, gate, fs, fc, fg = (native.modulation.unsqueeze(0)
                                         + modulation.float()).unbind(2)
        features = native.norm1(state).float() * (1 + scale) + shift
        state = state.float() + native.self_attn(features, lengths, grid, freqs).float() * gate
        semantic = state + native.cross_attn(native.norm3(state), context, None)
        encoding = video_time_encoding(semantic, tuple(map(int, grid[0])), video_times)
        initial_vo = ((native.cross_attn.v.weight, native.cross_attn.o.weight)
                      if mode == 'physical_vo_initial' else None)
        read = self.reader(semantic, word_addresses, physical_content, native_words,
            time_encoding=encoding, mean_values=mode == 'source_mean_values',
            initial_vo=initial_vo)
        result, _, _ = native_and_physical_ffn(native, self.ffn, semantic, read, fs, fc, fg)
        return result, read


class WanVideoBase(nn.Module):
    def forward(self, noisy, sigma, content, *, checkpointing=None):
        from wan.modules.model import sinusoidal_embedding_1d
        if noisy.ndim != 5 or noisy.shape[0] != 1:
            raise ValueError('Process one complete video per microbatch')
        if any(n % p for n, p in zip(noisy.shape[2:], self.wan.patch_size)):
            raise ValueError('Use the original patch-aligned video canvas')
        sigma = torch.as_tensor(sigma, device=noisy.device, dtype=torch.float32).reshape(())
        if not bool(torch.isfinite(sigma)) or not 0 <= float(sigma) <= 1:
            raise ValueError('Use one ordinary full-video diffusion coordinate')
        wan = self.wan
        wan.freqs = wan.freqs.to(noisy.device)
        state = wan.patch_embedding(noisy)
        geometry = tuple(state.shape[2:])
        if content['video_times'].shape != (1, geometry[0]):
            raise ValueError('Video timestamps and actual latent geometry differ')
        state = state.flatten(2).transpose(1, 2)
        input_patches = state
        levels = (sigma * 1000).expand(1, math.prod(geometry))
        with torch.autocast(noisy.device.type, enabled=False):
            embedding = wan.time_embedding(
                sinusoidal_embedding_1d(wan.freq_dim, levels.flatten()).float()[None])
            modulation = wan.time_projection(embedding).unflatten(-1, (6, wan.dim))
        grid = torch.tensor([geometry], dtype=torch.long)
        lengths = torch.tensor([math.prod(geometry)], dtype=torch.long)
        use_checkpoint = self.checkpointing if checkpointing is None else bool(checkpointing)
        site_map = dict(zip(self.sites, range(len(self.sites))))
        association_map = dict(zip(self.association_sites, range(len(self.association_sites))))
        pending_read = None
        for depth, native in enumerate(wan.blocks):
            if depth in site_map and content['source'] is not None:
                index = site_map[depth]
                site = self.physical_sites[index]
                source_inputs = content['source'][index]
                if getattr(site, 'uses_patch_history', False):
                    source_inputs = (*source_inputs, input_patches)
                args = (native, state, modulation, lengths, grid, wan.freqs,
                        content['context'], *source_inputs, content['native_words'],
                        content['video_times'], content['mode'])
                state, pending_read = (checkpoint(site, *args, use_reentrant=False)
                    if use_checkpoint and torch.is_grad_enabled() else site(*args))
            elif (depth in association_map and pending_read is not None
                  and content['mode'] != 'physical_association_off'
                  and not (content['mode'] == 'first_association_off'
                           and depth == self.association_sites[0])):
                module = self.associations[association_map[depth]]
                args = (native,state,modulation,lengths,grid,wan.freqs,
                        content['context'],pending_read,content['mode'])
                state = (checkpoint(module,*args,use_reentrant=False)
                         if use_checkpoint and torch.is_grad_enabled() else module(*args))
                pending_read = None
            else:
                args = (state, modulation, lengths, grid, wan.freqs, content['context'], None)
                state = (checkpoint(native, *args, use_reentrant=False)
                         if use_checkpoint and torch.is_grad_enabled() else native(*args))
                pending_read = None
        return wan.unpatchify(wan.head(state, embedding), grid)[0][None].float()
