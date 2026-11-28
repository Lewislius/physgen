"""Native attention executes once; physics is a full-width native FFN operand.

No whole-block subtraction, fixed-RMS division, or physics addition to visual V.
"""
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F


def split_heads(value, heads):
    return value.unflatten(-1, (heads, value.shape[-1]//heads)).transpose(1, 2)


def video_shape(state, grid):
    if state.shape[0] != 1 or grid.shape != (1, 3):
        raise ValueError('One complete video per microbatch')
    t, h, w = map(int, grid[0])
    if state.shape[1] != t*h*w:
        raise ValueError('Physical execution must preserve native token geometry')
    return t, h, w


def time_coordinates(state, grid):
    t, h, w = video_shape(state, grid)
    width = state.shape[-1]
    phase = torch.linspace(0, 1, t, device=state.device, dtype=torch.float32)
    frequency = torch.exp(torch.arange(width//2, device=state.device).float()
                          *(-math.log(10000.)/max(1, width//2-1)))
    angles = phase[:, None]*frequency[None]*2*math.pi
    return torch.cat((angles.sin(), angles.cos()), -1).repeat_interleave(h*w, 0)[None]


class LocalContext(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.conv = nn.Conv3d(width, width, 3, padding=1, padding_mode='replicate',
                              groups=width, bias=False)

    def forward(self, state, grid):
        t, h, w = video_shape(state, grid)
        volume = self.norm(state).transpose(1, 2).reshape(1, state.shape[-1], t, h, w)
        return self.conv(volume).flatten(2).transpose(1, 2)


class PhysicalReader(nn.Module):
    def __init__(self, block):
        super().__init__()
        attention = block.cross_attn
        self.heads = attention.num_heads
        self.query_norm = copy.deepcopy(block.norm3).float()
        for name in ('q', 'k', 'v', 'o', 'norm_q', 'norm_k'):
            setattr(self, name, copy.deepcopy(getattr(attention, name)).float())
        self.local_query = nn.Linear(block.dim, block.dim, bias=False)
        self.time_query = nn.Linear(block.dim, block.dim, bias=False)
        self.read_norm = nn.LayerNorm(block.dim, bias=False)
        nn.init.zeros_(self.local_query.weight)
        nn.init.zeros_(self.time_query.weight)

    def forward(self, state, local, memory, grid):
        features = self.query_norm(state)+self.local_query(local)+self.time_query(time_coordinates(state, grid))
        query = split_heads(self.norm_q(self.q(features)), self.heads)
        key = split_heads(self.norm_k(self.k(memory)), self.heads)
        value = split_heads(self.v(memory), self.heads)
        selected = F.scaled_dot_product_attention(query, key, value)
        return self.read_norm(self.o(selected.transpose(1, 2).flatten(2)))


class TemporalPhysicalContext(nn.Module):
    """Full-time context per spatial position, not an object trajectory.

Apply native 3D RoPE to true [T,H,W] positions BEFORE axial reshaping. Temporal
frequency units are unchanged; flattened spatial indices never become time.
"""
    def __init__(self, block):
        super().__init__()
        self.attention = copy.deepcopy(block.self_attn).float().requires_grad_(True)
        self.norm = copy.deepcopy(block.norm1).float()
        self.query_condition = nn.Linear(block.dim, block.dim, bias=False)
        self.key_condition = nn.Linear(block.dim, block.dim, bias=False)
        nn.init.zeros_(self.query_condition.weight)
        nn.init.zeros_(self.key_condition.weight)

    def forward(self, state, read, grid, freqs, shift, scale):
        from wan.modules.model import rope_apply
        t, h, w = video_shape(state, grid)
        a = self.attention
        features = self.norm(state).float()*(1+scale)+shift
        shape = (1, t*h*w, a.num_heads, a.head_dim)
        query = a.norm_q(a.q(features)+self.query_condition(read)).reshape(shape)
        key = a.norm_k(a.k(features)+self.key_condition(read)).reshape(shape)
        value = a.v(features).reshape(shape)
        # Official RoPE returns FP32. Match Q/K/V explicitly before SDPA,
        # including mixed-precision inference without relying on autocast.
        query = rope_apply(query, grid, freqs).to(value.dtype)
        key = rope_apply(key, grid, freqs).to(value.dtype)
        def axial(x):
            return x.reshape(t, h*w, a.num_heads, a.head_dim).permute(1, 2, 0, 3)
        result = F.scaled_dot_product_attention(axial(query), axial(key), axial(value))
        result = result.permute(2, 0, 1, 3).reshape(1, t*h*w, -1)
        return a.o(result)


class PhysicalExecution(nn.Module):
    def __init__(self, native_block, semantic_enabled=False):
        super().__init__()
        d = native_block.dim
        self.semantic_enabled = semantic_enabled
        self.local = LocalContext(d)
        self.reader = PhysicalReader(native_block).requires_grad_(True)
        self.temporal = TemporalPhysicalContext(native_block)
        self.condition = nn.Linear(d, d, bias=False)
        # Fusion of three D-wide inputs, not a D->small internal bottleneck.
        self.visual = nn.Linear(3*d, d, bias=False)
        self.ffn_update = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.ffn_update.weight)
        if semantic_enabled:
            self.semantic_value = nn.Linear(d, d, bias=False)
            nn.init.zeros_(self.semantic_value.weight)

    def semantic_update(self, native, post_self, context, memory, text_length):
        if not self.semantic_enabled:
            return torch.zeros_like(post_self)
        attention = native.cross_attn
        # Original prompt words query C. Padding is not a request word.
        words = context[:, :text_length]
        q = split_heads(attention.norm_k(attention.k(words)), attention.num_heads)
        k = split_heads(self.reader.norm_k(self.reader.k(memory)), self.reader.heads)
        v = split_heads(self.reader.v(memory), self.reader.heads)
        associated = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)
        associated = self.reader.read_norm(self.reader.o(associated))
        values = self.semantic_value(associated)
        values = F.pad(values, (0, 0, 0, context.shape[1]-text_length))
        # Preserve native video->caption Q/K and its padding policy exactly.
        q = split_heads(attention.norm_q(attention.q(native.norm3(post_self))), attention.num_heads)
        k = split_heads(attention.norm_k(attention.k(context)), attention.num_heads)
        result = F.scaled_dot_product_attention(q, k, split_heads(values, attention.num_heads))
        # Original output bias is already in the native text update.
        return F.linear(result.transpose(1, 2).flatten(2), attention.o.weight, None)

    def forward(self, native, state, mod, lengths, grid, freqs, context,
                memory, *, source_present=True, caption_present=True,
                request_context=None, text_length=None, mode='normal'):
        if mode not in ('normal', 'off', 'local_off', 'temporal_off', 'semantic_off'):
            raise ValueError(mode)
        shift, scale, gate, fs, fc, fg = (native.modulation.unsqueeze(0)+mod.float()).unbind(2)
        update = native.self_attn(native.norm1(state).float()*(1+scale)+shift, lengths, grid, freqs)
        post_self = state.float()+update.float()*gate
        semantic = post_self+native.cross_attn(native.norm3(post_self), context, None)
        active = source_present and mode != 'off'
        if active and mode != 'semantic_off':
            # Reasoning-only training retains request KEYS for placement while
            # ALL supplemental values still come from reasoning. The native
            # text-value path sees null. This trains semantic delivery as well
            # as physics, rather than forcing local physics to paint a scene.
            request_context=context if request_context is None else request_context
            semantic = semantic+self.semantic_update(native, post_self, request_context, memory, text_length)
        features = native.norm2(semantic).float()*(1+fc)+fs
        operand = torch.zeros_like(features)
        if active:
            local = self.local(semantic, grid)
            if mode == 'local_off':
                local = local*0
            read = self.reader(semantic, local, memory, grid)
            temporal = self.temporal(semantic, read, grid, freqs, shift, scale)
            if mode == 'temporal_off':
                temporal = temporal*0
            execution = F.silu(self.condition(read))*self.visual(torch.cat((features, local, temporal), -1))
            operand = self.ffn_update(execution)
        # One native FFN call; supervision reaches the actual executed state.
        result = semantic+native.ffn(features+operand).float()*fg
        ratio = operand.detach().square().mean().sqrt()/features.detach().square().mean().sqrt().clamp_min(1e-8)
        return result, ratio
