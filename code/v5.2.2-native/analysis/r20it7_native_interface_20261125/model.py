"""Unsubmitted whole-video candidate built around the native-interface probe.

A held training entry now exists. There is no scheduler submission or migration
from old IT7 weights. Original IT7 remains untouched; all starts use official
weights. The candidate keeps the user's 200+200 physical/joint budget.
"""
import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from experiments.physical_content_r20i7.physical_content.content import WordEnhancement, normalize
from experiments.physical_content_r20i7.physical_content.lora import install_video_lora
from experiments.physical_content_r20i7.physical_content.source_response import token_noise_levels
from interface import NativeConditionResponse


class CompleteReasoning(nn.Module):
    def __init__(self, source_width, heads, normalization):
        super().__init__()
        self.register_buffer('mean', normalization['mean'].detach().float().clone())
        self.register_buffer('scale', normalization['scale'].detach().float().clone())
        if self.mean.numel() != source_width or self.scale.numel() not in (1, source_width):
            raise ValueError('Use the existing complete reasoning normalization')
        if not bool(torch.isfinite(self.scale).all()) or not bool((self.scale > 0).all()):
            raise ValueError('Invalid source normalization')
        self.blocks = nn.ModuleList([WordEnhancement(source_width, heads) for _ in range(2)])

    def forward(self, evidence):
        if not any(str(s).strip() for s in evidence['relations']):
            return None
        with torch.autocast(evidence['words'].device.type, enabled=False):
            words = (evidence['words'].detach().float()-self.mean)/self.scale
            # This cache already contains Wan-projected word features. Do NOT
            # apply text_embedding to these 3072-wide rows a second time.
            native = evidence['native_condition'].detach().float()
            if words.ndim == 2:
                words, native = words[None], native[None]
            if words.shape[:2] != native.shape[:2] or not words.shape[1]:
                raise ValueError('Complete native and Qwen source rows must correspond')
            enhanced = words
            for block in self.blocks:
                enhanced = block(enhanced, words)
            return native, normalize(enhanced)


class NativeInterfaceVideo(nn.Module):
    schema = 'unsubmitted-native-interface-prototype-20261125'

    def __init__(self, wan, normalization, *, source_width=4096, source_heads=32,
                 sites=(0, 7, 14, 21, 28), checkpointing=True, interface_updates=200):
        super().__init__()
        self.wan = wan.requires_grad_(False).eval()
        self.sites = tuple(sites)
        if len(set(self.sites)) != len(self.sites) or any(i < 0 or i >= len(wan.blocks) for i in sites):
            raise ValueError('Use actual distinct backbone layer indices')
        self.source = CompleteReasoning(source_width, source_heads, normalization)
        self.physical_blocks = nn.ModuleList([NativeConditionResponse(wan.blocks[d], source_width) for d in sites])
        self.checkpointing = checkpointing
        self.interface_updates = int(interface_updates)
        if self.interface_updates < 0:
            raise ValueError('The physical-only phase length must be nonnegative')
        self.video_lora_targets = install_video_lora(
            self.wan, {'base': {'video_lora_rank': 32, 'video_lora_alpha': 32}})
        # install_video_lora creates trainable adapters; no subsequent blanket
        # requires_grad_(False) is allowed to freeze these copied/new paths.
        self.learned_names = tuple(n for n, p in self.named_parameters() if p.requires_grad)
        self.set_phase(1)

    def set_phase(self, update):
        if update < 1:
            raise ValueError('Use an actual positive update index')
        joint = update > self.interface_updates
        parameters = dict(self.named_parameters())
        for name in self.learned_names:
            parameters[name].requires_grad_(joint if name.startswith('wan.') else True)
        self.wan.eval()
        return 'joint' if joint else 'physical_generation'

    def optimizer_parameters(self):
        # Temporarily frozen LoRA must already belong to the optimizer. Building
        # the optimizer from requires_grad at update 1 silently omits phase two.
        parameters = dict(self.named_parameters())
        return [parameters[name] for name in self.learned_names]

    def train(self, mode=True):
        super().train(mode)
        self.wan.eval()
        return self

    def prepare_content(self, evidence, text, *, video_times):
        if text.ndim == 3:
            text = text[0]
        if text.ndim != 2 or not 0 < text.shape[0] <= self.wan.text_len:
            raise ValueError('Use the complete native caption sequence')
        with torch.no_grad():
            padded = torch.cat((text, text.new_zeros(self.wan.text_len-text.shape[0], text.shape[1])))
            context = self.wan.text_embedding(padded[None])
        return {'context': context, 'memory': self.source(evidence), 'video_times': video_times}

    @staticmethod
    def execute_site(native, physical, state, modulation, lengths, grid, freqs,
                     context, native_words, source_words, times, mean_values=False):
        shift, scale, gate, fs, fc, fg = (native.modulation.unsqueeze(0)+modulation.float()).unbind(2)
        features = native.norm1(state).float() * (1+scale) + shift
        attention_state = state.float() + native.self_attn(features, lengths, grid, freqs).float()*gate
        semantic = attention_state + native.cross_attn(native.norm3(attention_state), context, None)
        visual = native.norm2(semantic).float() * (1+fc) + fs
        preactivation = native.ffn[0](visual)
        output = semantic + native.ffn[2](native.ffn[1](preactivation)).float()*fg
        # The copied text query sees the same pre-caption state as its native
        # counterpart. The response acts on the post-caption semantic state.
        delta = physical(attention_state, semantic, native_words, source_words,
                         native, fs, fc, fg, preactivation=preactivation,
                         grid=tuple(map(int, grid[0])), video_times=times, mean_values=mean_values)
        return output + delta

    def forward(self, noisy, frame_sigma, content, *, mode='normal', checkpointing=None):
        from wan.modules.model import sinusoidal_embedding_1d
        if noisy.shape[0] != 1 or mode not in ('normal', 'off', 'source_mean_values'):
            raise ValueError('One complete video per microbatch and an explicit physical mode')
        use_checkpoint = self.checkpointing if checkpointing is None else checkpointing
        wan = self.wan
        wan.freqs = wan.freqs.to(noisy.device)
        state = wan.patch_embedding(noisy)
        geometry = tuple(state.shape[2:])
        if content['video_times'].shape != (1, geometry[0]):
            raise ValueError('Physical and latent time axes must match')
        frame_sigma = torch.as_tensor(frame_sigma, device=noisy.device)
        if frame_sigma.numel() == 1:
            frame_sigma = frame_sigma.reshape(()).expand(geometry[0])
        if frame_sigma.shape != (geometry[0],):
            raise ValueError('Noise coordinates must match the complete video')
        position = token_noise_levels(frame_sigma, *geometry[1:])*1000
        state = state.flatten(2).transpose(1, 2)
        with torch.autocast(noisy.device.type, enabled=False):
            embedding = wan.time_embedding(sinusoidal_embedding_1d(wan.freq_dim, position).float()[None])
            modulation = wan.time_projection(embedding).unflatten(-1, (6, wan.dim))
        grid = torch.tensor([geometry], dtype=torch.long)
        lengths = torch.tensor([math.prod(geometry)], dtype=torch.long)
        sites = dict(zip(self.sites, self.physical_blocks))
        for depth, native in enumerate(wan.blocks):
            if depth in sites and content['memory'] is not None and mode != 'off':
                n, r = content['memory']
                args = (native, sites[depth], state, modulation, lengths, grid,
                        wan.freqs, content['context'], n, r, content['video_times'], mode=='source_mean_values')
                state = (checkpoint(self.execute_site, *args, use_reentrant=False)
                         if use_checkpoint and torch.is_grad_enabled() else self.execute_site(*args))
            else:
                args = (state, modulation, lengths, grid, wan.freqs, content['context'], None)
                state = (checkpoint(native, *args, use_reentrant=False)
                         if use_checkpoint and torch.is_grad_enabled() else native(*args))
        return wan.unpatchify(wan.head(state, embedding), grid)[0][None].float()
