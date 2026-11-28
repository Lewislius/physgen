"""Research implementation of joint video/observable-relation Wan generation.

Not released for training. This is a new model, not the queued FFN-interface
candidate. Relation features are observations of VAE states, not physical laws.
"""
from __future__ import annotations

import copy
import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from experiments.physical_content_r20i7.physical_content.lora import install_video_lora


class JointRelationWan(nn.Module):
    schema = 'R20IT7.2-joint-relations-research-v1'
    modes = ('normal', 'off', 'reasoning_off', 'relation_off', 'source_mean_values')

    def __init__(self, wan, normalization, relation_channels, *, source_width=4096,
                 sites=(0, 7, 14, 21, 28), checkpointing=True):
        super().__init__()
        self.wan = wan.requires_grad_(False).eval()
        self.sites = tuple(sites)
        if len(set(sites)) != len(sites) or any(d < 0 or d >= len(wan.blocks) for d in sites):
            raise ValueError('Injection sites are actual distinct native layer indices')
        if wan.patch_size[0] != 1:
            raise ValueError('This contract requires the native temporal patch size 1')
        self.register_buffer('source_mean', normalization['mean'].detach().float().clone())
        self.register_buffer('source_scale', normalization['scale'].detach().float().clone())
        if self.source_mean.numel() != source_width or self.source_scale.numel() not in (1, source_width):
            raise ValueError('Source normalization must match complete cached Qwen words')
        if not bool(torch.isfinite(self.source_scale).all() and (self.source_scale > 0).all()):
            raise ValueError('Invalid source normalization')
        self.source_bridges = nn.ModuleList([
            nn.Linear(source_width, wan.dim, bias=False) for _ in self.sites])
        for bridge in self.source_bridges:
            nn.init.zeros_(bridge.weight)
        self.relation_channels = int(relation_channels)
        if self.relation_channels <= 0:
            raise ValueError('Need at least one observed relation')
        self.relation_input = nn.Conv3d(self.relation_channels, wan.dim,
            kernel_size=wan.patch_size, stride=wan.patch_size, bias=False)
        nn.init.zeros_(self.relation_input.weight)
        # Three measured clock scalars, not a reduction of video hidden features.
        self.clock_input = nn.Linear(3, wan.dim, bias=False)
        nn.init.zeros_(self.clock_input.weight)
        self.relation_head = copy.deepcopy(wan.head).requires_grad_(True)
        self.relation_head.out_dim = self.relation_channels
        self.relation_head.head = nn.Linear(wan.dim,
            self.relation_channels * math.prod(wan.patch_size))
        nn.init.zeros_(self.relation_head.head.weight)
        nn.init.zeros_(self.relation_head.head.bias)
        self.video_lora_targets = install_video_lora(wan,
            {'base': {'video_lora_rank': 32, 'video_lora_alpha': 32}})
        self.checkpointing = bool(checkpointing)
        self.learned_names = tuple(n for n, p in self.named_parameters() if p.requires_grad)

    def train(self, mode=True):
        super().train(mode)
        self.wan.eval()
        return self

    def prepare_content(self, evidence, text, *, video_times, mode='normal'):
        if mode not in self.modes:
            raise ValueError('Unknown intervention')
        if text.ndim == 3:
            if text.shape[0] != 1:
                raise ValueError('One complete video per microbatch')
            text = text[0]
        if text.ndim != 2 or not 0 < text.shape[0] <= self.wan.text_len:
            raise ValueError('Use the complete native caption, without truncation')
        cap_len = text.shape[0]
        with torch.no_grad():
            padded = torch.cat((text, text.new_zeros(self.wan.text_len-cap_len, text.shape[1])))
            context = self.wan.text_embedding(padded[None])
        present = any(str(s).strip() for s in evidence['relations'])
        source_contexts = None
        if present and mode not in ('off', 'reasoning_off'):
            # These are word-aligned, per-sentence native projected features;
            # they are NOT raw 4096-wide T5 tokens and must not be re-embedded.
            words, native = evidence['words'], evidence['native_condition']
            if words.ndim == 2:
                words, native = words[None], native[None]
            if words.shape[:2] != native.shape[:2] or native.shape[-1] != self.wan.dim or words.shape[0] != 1:
                raise ValueError('Qwen/native source words must correspond exactly')
            if words.shape[1] == 0:
                raise ValueError('Nonempty reasoning cannot have zero source words')
            with torch.autocast(words.device.type, enabled=False):
                words = (words.detach().float()-self.source_mean)/self.source_scale
                native = native.detach().float()
                if mode == 'source_mean_values':
                    words = words.mean(1, keepdim=True).expand_as(words)
                    native = native.mean(1, keepdim=True).expand_as(native)
                source_contexts = []
                length = cap_len + native.shape[1]
                # Replace only unused native padding. If the combined sequence
                # is longer than text_len, retain every word and grow context.
                remaining = max(self.wan.text_len-length, 0)
                for bridge in self.source_bridges:
                    source = native + bridge(words)
                    source_contexts.append(torch.cat((context[:, :cap_len].float(), source,
                        context[:, cap_len:cap_len+remaining].float()), 1))
                source_contexts = tuple(source_contexts)
        if video_times.ndim != 2 or video_times.shape[0] != 1:
            raise ValueError('Clock times must be [1, latent_time]')
        if not bool(torch.isfinite(video_times).all()) or not bool((video_times[:, 1:] > video_times[:, :-1]).all()):
            raise ValueError('Use finite strictly increasing true timestamps')
        times = video_times-video_times[:, :1]
        duration = times[:, -1:]
        progress = times/duration if times.shape[1] > 1 else torch.zeros_like(times)
        clock = torch.stack((times, progress, torch.log1p(duration).expand_as(times)), -1).float()
        return dict(context=context, source_contexts=source_contexts, clock=clock, mode=mode)

    @staticmethod
    def _unpatchify(tokens, geometry, patch, channels):
        t, h, w = geometry
        pt, ph, pw = patch
        return tokens.reshape(1, t, h, w, pt, ph, pw, channels).permute(
            0, 7, 1, 4, 2, 5, 3, 6).reshape(1, channels, t*pt, h*ph, w*pw)

    def forward(self, noisy_video, noisy_relation, sigma, content, *, relation_valid,
                checkpointing=None):
        from wan.modules.model import sinusoidal_embedding_1d
        if noisy_video.ndim != 5 or noisy_video.shape[0] != 1:
            raise ValueError('One complete video per microbatch')
        if noisy_relation.shape != (1, self.relation_channels, *noisy_video.shape[2:]):
            raise ValueError('Relation and native video grids must coincide')
        if relation_valid.shape != noisy_relation.shape or relation_valid.dtype != torch.bool:
            raise ValueError('Explicit relation validity must match the entire grid')
        if any(n % p for n, p in zip(noisy_video.shape[2:], self.wan.patch_size)):
            raise ValueError('Use the native patch-aligned padded canvas')
        sigma = torch.as_tensor(sigma, device=noisy_video.device, dtype=torch.float32)
        if sigma.numel() != 1:
            raise ValueError('One shared diffusion noise coordinate for the full video and relation')
        use_checkpoint = self.checkpointing if checkpointing is None else checkpointing
        wan = self.wan
        wan.freqs = wan.freqs.to(noisy_video.device)
        state = wan.patch_embedding(noisy_video)
        geometry = tuple(state.shape[2:])
        if content['clock'].shape != (1, geometry[0], 3):
            raise ValueError('True timestamps and latent time do not match')
        if content['mode'] not in ('off', 'relation_off'):
            state = state + self.relation_input(noisy_relation.masked_fill(~relation_valid, 0))
        if content['mode'] != 'off':
            clock = self.clock_input(content['clock'])
            state = state + clock.transpose(1, 2)[..., None, None]
        state = state.flatten(2).transpose(1, 2)
        length = math.prod(geometry)
        levels = (sigma*1000).reshape(1).expand(length)
        with torch.autocast(noisy_video.device.type, enabled=False):
            embedding = wan.time_embedding(sinusoidal_embedding_1d(wan.freq_dim, levels).float()[None])
            modulation = wan.time_projection(embedding).unflatten(-1, (6, wan.dim))
        grid, lengths = torch.tensor([geometry], dtype=torch.long), torch.tensor([length], dtype=torch.long)
        sites = {depth: index for index, depth in enumerate(self.sites)}
        for depth, native in enumerate(wan.blocks):
            context = content['context']
            if depth in sites and content['source_contexts'] is not None:
                context = content['source_contexts'][sites[depth]]
            args = (state, modulation, lengths, grid, wan.freqs, context, None)
            state = checkpoint(native, *args, use_reentrant=False) if use_checkpoint and torch.is_grad_enabled() else native(*args)
        video = wan.unpatchify(wan.head(state, embedding), grid)[0][None].float()
        relation = self._unpatchify(self.relation_head(state, embedding), geometry,
                                   wan.patch_size, self.relation_channels).float()
        return video, relation.masked_fill(~relation_valid, 0)
