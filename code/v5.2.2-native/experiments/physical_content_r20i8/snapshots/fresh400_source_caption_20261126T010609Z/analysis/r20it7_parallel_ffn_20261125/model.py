"""Isolated IT7-based source-query / private-FFN whole-video prototype.

Original IT7 artifacts are not changed. There is no training submission entry.
The frozen MLLM is a condition-extraction module, not a reward or teacher.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from experiments.physical_content_r20i7.physical_content.lora import FrozenBaseLoRALinear
from experiments.physical_content_r20i7.physical_content.source_response import video_time_encoding
from analysis.r20it7_parallel_ffn_20261125.metaqueries import FrozenMetaQueries, SourceRelationEnhancement
from analysis.r20it7_parallel_ffn_20261125.parallel_ffn import ParallelPhysicalFFN, native_and_physical_ffn
from analysis.r20it7_parallel_ffn_20261125.source_word_interaction import SourceWordInteraction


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


class MetaQueryPhysicalWan(nn.Module):
    schema = 'IT7-parallel-FFN-metaquery-research-v1'
    modes = ('normal', 'off', 'metaquery_off', 'source_mean_values')

    def __init__(self, wan, text_model, normalization, *, source_width=4096,
                 source_heads=32, queries_per_site=16, sites=(0, 7, 14, 21, 28),
                 rank=32, checkpointing=True):
        super().__init__()
        self.wan = wan.requires_grad_(False)
        self.sites = tuple(sites)
        if (len(set(sites)) != len(sites) or not sites
                or any(i < 0 or i >= len(wan.blocks) for i in sites)):
            raise ValueError('Use distinct actual native block depths')
        if wan.patch_size[0] != 1:
            raise ValueError('Actual video timestamps currently match native time patch one')
        self.register_buffer('source_mean', normalization['mean'].detach().float().clone())
        self.register_buffer('source_scale', normalization['scale'].detach().float().clone())
        if (self.source_mean.numel() != source_width or self.source_scale.numel() not in (1, source_width)
                or not bool(torch.isfinite(self.source_mean).all())
                or not bool(torch.isfinite(self.source_scale).all() and (self.source_scale > 0).all())):
            raise ValueError('Use the existing complete-reasoning feature normalization')
        self.metaquery = FrozenMetaQueries(text_model, sites=len(sites),
            queries_per_site=queries_per_site, checkpointing=checkpointing)
        if self.metaquery.width != source_width:
            raise ValueError('Queries retain the original Qwen feature width')
        self.enhancers = nn.ModuleList([SourceRelationEnhancement(source_width, source_heads) for _ in sites])
        # Copies must precede native LoRA, and each depth is initialized from
        # that exact depth. No module/parameter sharing between physical sites.
        self.physical_sites = nn.ModuleList([PhysicalSite(wan.blocks[d], source_width) for d in sites])
        self.lora_targets = install_native_lora(wan, rank)
        self.checkpointing = bool(checkpointing)

    def train(self, mode=True):
        super().train(mode)
        self.wan.eval()
        self.metaquery.train(mode)
        return self

    def prepare_content(self, evidence, text, *, video_times, prefix_ids=None, mode='normal'):
        if mode not in self.modes:
            raise ValueError('Unknown physical intervention')
        text = text[0] if text.ndim == 3 and text.shape[0] == 1 else text
        if text.ndim != 2 or not 0 < text.shape[0] <= self.wan.text_len:
            raise ValueError('Use the complete original native caption input')
        if (video_times.ndim != 2 or video_times.shape[0] != 1 or video_times.shape[1] < 2
                or not bool(torch.isfinite(video_times).all())
                or not bool((video_times[:, 1:] > video_times[:, :-1]).all())):
            raise ValueError('Use actual ordered full-video latent presentation times')
        with torch.no_grad():
            padded = torch.cat((text, text.new_zeros(self.wan.text_len-len(text), text.shape[1])))
            caption = self.wan.text_embedding(padded[None])
        present = any(str(s).strip() for s in evidence['relations']) and mode != 'off'
        source, native = None, None
        if present:
            words, native = evidence['words'].detach(), evidence['native_condition'].detach()
            if words.ndim == 2:
                words, native = words[None], native[None]
            if (words.shape[:2] != native.shape[:2] or words.shape[0] != 1
                    or words.shape[1] == 0 or native.shape[-1] != self.wan.dim):
                raise ValueError('Retain one corresponding Qwen/native row per complete source word')
            words = F.layer_norm((words.float()-self.source_mean)/self.source_scale,
                                 (self.metaquery.width,))
            native = native.float()  # Already projected by official Wan text_embedding.
            if mode == 'metaquery_off':
                source = tuple(words for _ in self.sites)
            else:
                if prefix_ids is None:
                    raise ValueError('Actual frozen-MLLM queries require the full tokenized prefix')
                query_states = self.metaquery(prefix_ids)
                source = tuple(enhancer(words, query) for enhancer, query in zip(self.enhancers, query_states))
        return dict(context=caption, source=source, native_words=native,
                    video_times=video_times, mode=mode)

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
