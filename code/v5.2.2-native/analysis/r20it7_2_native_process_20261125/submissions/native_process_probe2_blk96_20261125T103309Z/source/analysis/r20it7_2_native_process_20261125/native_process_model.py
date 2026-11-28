"""Native text/video co-adaptation with complete reasoning conditioning.

This research model removes the separate physical appearance executor. Native
caption attention, video attention and FFNs jointly learn the actual video
objective. It is NOT the withdrawn 107-channel joint-relation model: there is
one native video input, one native output, no relation codec/head/state.

The context interface reuses an established idea (FRTC). It is not claimed as a
new invention or intrinsically safe. The candidate research contribution is its
combination with an output-level, full-state process objective.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from experiments.physical_content_r20i7.physical_content.lora import FrozenBaseLoRALinear


class ClockedNativeCrossAttention(nn.Module):
    """The native attention, with actual video time in its existing query.

    No second softmax/output, no output-bias duplication. The clock is also
    present in reasoning-off and joint-null, so source controls do not silently
    remove physical time conditioning.
    """
    def __init__(self, native):
        super().__init__()
        self.dim, self.num_heads, self.head_dim = native.dim, native.num_heads, native.head_dim
        for name in ('q', 'k', 'v', 'o', 'norm_q', 'norm_k'):
            setattr(self, name, getattr(native, name))
        self.clock_query = nn.Linear(3, native.dim, bias=False)
        nn.init.zeros_(self.clock_query.weight)

    def forward(self, x, context, context_lens):
        from wan.modules.model import flash_attention
        clock = None
        if isinstance(context, tuple):
            context, clock = context
        raw_q = self.q(x)
        if clock is not None:
            raw_q = raw_q+self.clock_query(clock.float()).to(raw_q.dtype)
        b, heads, dim = x.shape[0], self.num_heads, self.head_dim
        q = self.norm_q(raw_q).view(b, -1, heads, dim)
        k = self.norm_k(self.k(context)).view(b, -1, heads, dim)
        v = self.v(context).view(b, -1, heads, dim)
        return self.o(flash_attention(q, k, v, k_lens=context_lens).flatten(2))


def install_joint_lora(wan, rank=32):
    """Private rank-r adapters; the VIDEO/TEXT representations remain full width."""
    installed = []
    for depth, block in enumerate(wan.blocks):
        for kind in ('self_attn', 'cross_attn'):
            attention = getattr(block, kind)
            for name in ('q', 'k', 'v', 'o'):
                base = getattr(attention, name)
                if not isinstance(base, nn.Linear):
                    raise TypeError('Load official weights without pre-existing adapters')
                setattr(attention, name, FrozenBaseLoRALinear(base, rank, rank))
                installed.append(f'blocks.{depth}.{kind}.{name}')
        for index in (0, 2):
            base = block.ffn[index]
            if not isinstance(base, nn.Linear):
                raise TypeError('Expected the official Linear-GELU-Linear FFN')
            block.ffn[index] = FrozenBaseLoRALinear(base, rank, rank)
            installed.append(f'blocks.{depth}.ffn.{index}')
    return tuple(installed)


class NativeProcessWan(nn.Module):
    schema = 'R20IT7.2-native-process-research-v1'
    modes = ('normal', 'reasoning_off', 'qwen_off', 'source_mean_values')

    def __init__(self, wan, normalization, *, source_width=4096,
                 sites=(0, 7, 14, 21, 28), rank=32, checkpointing=True):
        super().__init__()
        self.wan = wan.requires_grad_(False).eval()
        self.sites = tuple(sites)
        if len(set(sites)) != len(sites) or any(i < 0 or i >= len(wan.blocks) for i in sites):
            raise ValueError('Use actual distinct native depths')
        if wan.patch_size[0] != 1 or wan.in_dim != wan.out_dim:
            raise ValueError('This model uses the native whole-video TI2V geometry')
        self.register_buffer('source_mean', normalization['mean'].detach().float().clone())
        self.register_buffer('source_scale', normalization['scale'].detach().float().clone())
        if self.source_mean.numel() != source_width or self.source_scale.numel() not in (1, source_width):
            raise ValueError('Use the matching training-only Qwen normalization')
        if not bool(torch.isfinite(self.source_scale).all() and (self.source_scale > 0).all()):
            raise ValueError('Invalid source scale')
        # Independent full-width content bridges, not shared values or a new
        # randomly initialized 282M-parameter reasoning transformer.
        self.source_bridges = nn.ModuleList([nn.Linear(source_width, wan.dim, bias=False)
                                            for _ in sites])
        for bridge in self.source_bridges:
            nn.init.zeros_(bridge.weight)
        for depth in sites:
            wan.blocks[depth].cross_attn = ClockedNativeCrossAttention(wan.blocks[depth].cross_attn)
        self.lora_targets = install_joint_lora(wan, rank)
        self.checkpointing = bool(checkpointing)

    def train(self, mode=True):
        super().train(mode)
        self.wan.eval()
        return self

    def prepare_content(self, evidence, text, *, video_times, mode='normal'):
        if mode not in self.modes:
            raise ValueError('Unknown research intervention')
        if text.ndim == 3 and text.shape[0] == 1:
            text = text[0]
        if text.ndim != 2 or not 0 < text.shape[0] <= self.wan.text_len:
            raise ValueError('A complete native caption is required; do not truncate it')
        if video_times.ndim != 2 or video_times.shape[0] != 1 or video_times.shape[1] < 2:
            raise ValueError('Measured whole-video latent timestamps required')
        if not bool(torch.isfinite(video_times).all() and (video_times[:, 1:] > video_times[:, :-1]).all()):
            raise ValueError('Video timestamps must be finite and increasing')
        with torch.no_grad():
            padded = torch.cat((text, text.new_zeros(self.wan.text_len-len(text), text.shape[1])))
            caption = self.wan.text_embedding(padded[None])
        contexts = None
        source_present = any(str(s).strip() for s in evidence['relations'])
        if source_present and mode != 'reasoning_off':
            qwen, native = evidence['words'], evidence['native_condition']
            if qwen.ndim == 2:
                qwen, native = qwen[None], native[None]
            if qwen.shape[:2] != native.shape[:2] or qwen.shape[0] != 1 or native.shape[-1] != self.wan.dim:
                raise ValueError('Use corresponding complete Qwen/native reasoning words')
            if qwen.shape[1] == 0:
                raise ValueError('Nonempty reasoning must contain source words')
            with torch.autocast(qwen.device.type, enabled=False):
                qwen = (qwen.detach().float()-self.source_mean)/self.source_scale
                native = native.detach().float()  # Already projected 3072-wide; NOT raw T5.
                if mode == 'source_mean_values':
                    qwen = qwen.mean(1, keepdim=True).expand_as(qwen)
                    native = native.mean(1, keepdim=True).expand_as(native)
                remaining = max(0, self.wan.text_len-len(text)-native.shape[1])
                contexts = []
                for source_bridge in self.source_bridges:
                    source = native if mode == 'qwen_off' else native+source_bridge(qwen)
                    contexts.append(torch.cat((caption[:, :len(text)].float(), source,
                                               caption[:, len(text):len(text)+remaining].float()), 1))
        elapsed = (video_times-video_times[:, :1]).detach().float()
        duration = elapsed[:, -1:]
        # Video time and diffusion noise are distinct axes. The clock goes in
        # the query, never into an extra content/value token or amplitude gate.
        clock = torch.stack((elapsed, elapsed/duration,
                             duration.log1p().expand_as(elapsed)), -1)
        # Nonempty reasoning deliberately changes the initial context; zero
        # bridge initialization does NOT make this equal to caption-only Wan.
        return dict(caption=caption, contexts=None if contexts is None else tuple(contexts),
                    clock=clock, latent_frames=video_times.shape[1], mode=mode)

    def forward(self, noisy_video, sigma, content, *, checkpointing=None):
        from wan.modules.model import sinusoidal_embedding_1d
        if noisy_video.ndim != 5 or noisy_video.shape[0] != 1:
            raise ValueError('One complete video per microbatch')
        if any(n % p for n, p in zip(noisy_video.shape[2:], self.wan.patch_size)):
            raise ValueError('Use the official patch-aligned canvas')
        s = torch.as_tensor(sigma, device=noisy_video.device, dtype=torch.float32).reshape(())
        if not bool(torch.isfinite(s)) or not 0 <= float(s) <= 1:
            raise ValueError('Shared whole-video FM noise coordinate required')
        wan = self.wan
        wan.freqs = wan.freqs.to(noisy_video.device)
        state = wan.patch_embedding(noisy_video)
        geometry = tuple(state.shape[2:])
        if content['latent_frames'] != geometry[0]:
            raise ValueError('Timestamp count disagrees with the actual native time grid')
        state = state.flatten(2).transpose(1, 2)
        length = math.prod(geometry)
        clock = content['clock'][:, :, None, :].expand(1, geometry[0], geometry[1]*geometry[2], 3).reshape(1, length, 3)
        levels = (s*1000).expand(1, length)
        with torch.autocast(noisy_video.device.type, enabled=False):
            embedding = wan.time_embedding(sinusoidal_embedding_1d(wan.freq_dim, levels.flatten()).unflatten(0, (1, length)).float())
            modulation = wan.time_projection(embedding).unflatten(-1, (6, wan.dim))
        grid = torch.tensor([geometry], dtype=torch.long)
        lengths = torch.tensor([length], dtype=torch.long)
        site_map = dict(zip(self.sites, range(len(self.sites))))
        use_checkpoint = self.checkpointing if checkpointing is None else checkpointing
        for depth, block in enumerate(wan.blocks):
            context = content['caption']
            if depth in site_map and content['contexts'] is not None:
                context = content['contexts'][site_map[depth]]
            if depth in site_map:
                context = (context, clock)
            args = (state, modulation, lengths, grid, wan.freqs, context, None)
            state = checkpoint(block, *args, use_reentrant=False) if use_checkpoint and torch.is_grad_enabled() else block(*args)
        return wan.unpatchify(wan.head(state, embedding), grid)[0][None].float()


def loss(model_prediction, flow_task, clean, valid, times, *, process_weight=.1,
         process_generator=None):
    from experiments.physical_content_r20i7.physical_content.objectives import full_video_objective
    from .process_kernel import whole_video_process
    generation, terms = full_video_objective(model_prediction, flow_task, valid,
                                              tail_weight=.2, fine_tail=True)
    process = whole_video_process(clean, model_prediction.float()-flow_task.target.float(),
                                 valid, times, flow_task.frame_sigma[0], generator=process_generator)
    total = generation+process_weight*process
    return total, dict(**terms, generation=generation, process=process,
                       weighted_process=process_weight*process, total=total)
