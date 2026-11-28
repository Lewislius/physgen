"""Existing same-depth physical sites and unchanged whole-video Wan forward."""
import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from experiments.physical_content_r20i7.physical_content.lora import FrozenBaseLoRALinear
from experiments.physical_content_r20i7.physical_content.source_response import video_time_encoding
from experiments.physical_content_r20i8.physical_content.parallel_ffn import ParallelPhysicalFFN, native_and_physical_ffn
from experiments.physical_content_r20i8.physical_content.source_word_interaction import SourceWordInteraction


def install_native_lora(wan, rank):
    """Native VIDEO/FFN co-adaptation; caption Q/K/V/O remain frozen.

    IT7's physical-off control restores semantics without caption adapters.
    There is currently no independent evidence to add caption LoRA as another
    main change. MetaQueries and the source connector learn semantic extraction.
    """
    if rank < 1:
        raise ValueError('A positive native LoRA rank is required')
    targets = []
    for depth, block in enumerate(wan.blocks):
        for kind in ('self_attn',):
            for name in ('q', 'k', 'v', 'o'):
                operator = getattr(getattr(block, kind), name)
                if not isinstance(operator, nn.Linear):
                    raise TypeError('Initialize from official native weights before wrapping')
                setattr(getattr(block, kind), name, FrozenBaseLoRALinear(operator, rank, rank))
                targets.append(f'blocks.{depth}.{kind}.{name}')
        for index in (0, 2):
            operator = block.ffn[index]
            if not isinstance(operator, nn.Linear):
                raise TypeError('Initialize independent physical FFNs before native LoRA')
            block.ffn[index] = FrozenBaseLoRALinear(operator, rank, rank)
            targets.append(f'blocks.{depth}.ffn.{index}')
    return tuple(targets)


class PhysicalSite(nn.Module):
    def __init__(self, native, source_width):
        super().__init__()
        self.reader = SourceWordInteraction(native, source_width)
        self.ffn = ParallelPhysicalFFN(native)

    def forward(self, native, state, modulation, lengths, grid, freqs, context,
                words, native_words, video_times, mean_values):
        shift, scale, gate, fs, fc, fg = (native.modulation.unsqueeze(0)+modulation.float()).unbind(2)
        features = native.norm1(state).float()*(1+scale)+shift
        state = state.float()+native.self_attn(features, lengths, grid, freqs).float()*gate
        semantic = state+native.cross_attn(native.norm3(state), context, None)
        encoding = video_time_encoding(semantic, tuple(map(int, grid[0])), video_times)
        read = self.reader(semantic, words, native_words,
                           time_encoding=encoding, mean_values=mean_values)
        result, _, _ = native_and_physical_ffn(native, self.ffn, semantic, read, fs, fc, fg)
        return result


class WanVideoBase(nn.Module):
    def forward(self, noisy, sigma, content, *, checkpointing=None):
        from wan.modules.model import sinusoidal_embedding_1d
        if noisy.ndim != 5 or noisy.shape[0] != 1:
            raise ValueError('One complete video per microbatch')
        if any(n % p for n, p in zip(noisy.shape[2:], self.wan.patch_size)):
            raise ValueError('Use the official patch-aligned video canvas')
        sigma = torch.as_tensor(sigma, device=noisy.device, dtype=torch.float32).reshape(())
        if not bool(torch.isfinite(sigma)) or not 0 <= float(sigma) <= 1:
            raise ValueError('One ordinary full-video diffusion coordinate is required')
        wan = self.wan
        wan.freqs = wan.freqs.to(noisy.device)
        state = wan.patch_embedding(noisy)
        geometry = tuple(state.shape[2:])
        if content['video_times'].shape != (1, geometry[0]):
            raise ValueError('Measured video time and actual latent geometry differ')
        state = state.flatten(2).transpose(1, 2)
        levels = (sigma*1000).expand(1, math.prod(geometry))
        with torch.autocast(noisy.device.type, enabled=False):
            embedding = wan.time_embedding(sinusoidal_embedding_1d(wan.freq_dim, levels.flatten()).float()[None])
            modulation = wan.time_projection(embedding).unflatten(-1, (6, wan.dim))
        grid = torch.tensor([geometry], dtype=torch.long)
        lengths = torch.tensor([math.prod(geometry)], dtype=torch.long)
        use_checkpoint = self.checkpointing if checkpointing is None else bool(checkpointing)
        site_map = dict(zip(self.sites, range(len(self.sites))))
        for depth, native in enumerate(wan.blocks):
            if depth in site_map and content['source'] is not None:
                index = site_map[depth]
                args = (native, state, modulation, lengths, grid, wan.freqs, content['context'],
                        content['source'][index], content['native_words'], content['video_times'],
                        content['mode'] == 'source_mean_values')
                site = self.physical_sites[index]
                state = (checkpoint(site, *args, use_reentrant=False)
                         if use_checkpoint and torch.is_grad_enabled() else site(*args))
            else:
                args = (state, modulation, lengths, grid, wan.freqs, content['context'], None)
                state = (checkpoint(native, *args, use_reentrant=False)
                         if use_checkpoint and torch.is_grad_enabled() else native(*args))
        return wan.unpatchify(wan.head(state, embedding), grid)[0][None].float()
