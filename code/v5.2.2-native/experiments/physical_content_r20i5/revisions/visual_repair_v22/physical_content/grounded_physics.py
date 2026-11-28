"""Physical relation edits executed using native visual values, at full width."""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

def unit_rms(value):
    value = value.float()
    return value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6)


def native_block_with_read_state(block, state, native_mod, lengths, grid, freqs, context):
    """Expose the one native text update without altering Wan arithmetic."""
    shift, scale, gate, ff_shift, ff_scale, ff_gate = (
        block.modulation.unsqueeze(0) + native_mod.float()).unbind(2)
    attended = block.self_attn(block.norm1(state).float() * (1 + scale) + shift,
                               lengths, grid, freqs)
    state = state.float() + attended.float() * gate
    read_state = block.norm3(state)
    text_delta = block.cross_attn(read_state, context, None)
    state = state + text_delta
    state = state + block.ffn(block.norm2(state).float() * (1 + ff_scale)
                              + ff_shift).float() * ff_gate
    return state, read_state, text_delta


def spatial_attention(query, key, value, grid):
    """Within-frame 3x3 reads on the full video grid; no clips or tracked regions.

    Q/K already use the official three-dimensional video RoPE. Spatial padding
    is excluded from the softmax. Every row is a convex combination of real
    visual values, so equal local values cannot receive an invented color/value.
    """
    batch, length, heads, dim = query.shape
    frames, height, width = (int(v) for v in grid[0])
    if length != frames*height*width:
        raise ValueError('Local relation read and actual video geometry disagree')
    q = query.reshape(batch, frames, height, width, heads, dim).float()
    k = key.reshape(batch, frames, height, width, heads, dim).permute(0, 1, 4, 5, 2, 3)
    v = value.reshape(batch, frames, height, width, heads, dim).permute(0, 1, 4, 5, 2, 3)
    k, v = F.pad(k, (1, 1, 1, 1)), F.pad(v, (1, 1, 1, 1))
    valid = F.pad(torch.ones(height, width, dtype=torch.bool, device=query.device), (1, 1, 1, 1))
    offsets = [(y, x) for y in range(3) for x in range(3)]
    scores = []
    for y, x in offsets:
        neighbor = k[..., y:y+height, x:x+width].permute(0, 1, 4, 5, 2, 3)
        score = (q*neighbor.float()).sum(-1)/math.sqrt(dim)
        support = valid[y:y+height, x:x+width][None, None, :, :, None]
        scores.append(score.masked_fill(~support, -torch.inf))
    weights = torch.stack(scores, -1).softmax(-1)
    result = torch.zeros_like(q)
    for index, (y, x) in enumerate(offsets):
        neighbor = v[..., y:y+height, x:x+width].permute(0, 1, 4, 5, 2, 3)
        result = result + weights[..., index, None]*neighbor.float()
    return result.reshape(batch, length, heads*dim)


class GroundedCondition(nn.Module):
    """IT3 direct read, source-only values and native-request-associated read."""
    def __init__(self, native_attention):
        super().__init__()
        self.width = native_attention.dim
        self.heads = native_attention.num_heads
        self.head_dim = self.width // self.heads
        self.query = copy.deepcopy(native_attention.q).float().requires_grad_(True)
        self.query_norm = copy.deepcopy(native_attention.norm_q).float().requires_grad_(True)
        self.key_norm = copy.deepcopy(native_attention.norm_k).float().requires_grad_(True)
        self.key = nn.Linear(self.width, self.width, bias=False)
        self.value = nn.Linear(self.width, self.width, bias=False)
        with torch.no_grad():
            self.key.weight.copy_(native_attention.k.weight)
            self.value.weight.copy_(native_attention.v.weight)
        self.video_to_content = nn.Linear(self.width, self.width, bias=False)
        self.specific_key = nn.Linear(self.width, self.width, bias=False)
        self.specific_value = nn.Linear(self.width, self.width, bias=False)
        for layer in (self.video_to_content, self.specific_key, self.specific_value):
            nn.init.zeros_(layer.weight)

    def split(self, value):
        return value.reshape(value.shape[0], value.shape[1], self.heads,
                             self.head_dim).transpose(1, 2)

    def merge(self, value):
        return value.transpose(1, 2).flatten(2)

    def forward(self, read_state, route, execute, native_attention, context,
                text_mask, groups):
        query = self.split(self.query_norm(self.query(read_state))).float()
        key = self.key(route) + self.specific_key(unit_rms(route-route.mean(1, keepdim=True)))
        key = self.split(self.key_norm(key)).float()
        score = query @ key.transpose(-1, -2) / math.sqrt(self.head_dim)
        source = execute + self.specific_value(unit_rms(execute-execute.mean(1, keepdim=True)))
        source_values = self.split(self.value(source))
        weights = score.softmax(-1)
        video = self.split(unit_rms(read_state))
        back_read = score.transpose(-1, -2).softmax(-1) @ (video-video.mean(2, keepdim=True))
        grounded = source + self.video_to_content(self.merge(back_read))
        values = self.split(self.value(grounded))
        direct = self.merge(weights.to(values.dtype) @ values)
        associated = self.associate(read_state, native_attention, context, text_mask,
                                    groups, key, source_values)
        return direct, associated

    def associate(self, read_state, attention, context, text_mask, groups, keys, values):
        if not bool(text_mask.any()):
            return read_state.new_zeros(read_state.shape)
        text_keys = self.split(attention.norm_k(attention.k(context))).float()
        video_query = self.split(attention.norm_q(attention.q(read_state))).float()
        counts = torch.bincount(groups).float()
        prior = -counts[groups].log()
        binding = (text_keys @ keys.transpose(-1, -2)/math.sqrt(self.head_dim)+prior).softmax(-1)
        centered = values-values.mean(2, keepdim=True)
        request_values = binding.to(centered.dtype) @ centered
        associated = F.scaled_dot_product_attention(
            video_query, text_keys, request_values.float(),
            attn_mask=text_mask[:, None, None, :])
        return self.merge(associated)


class GroundedPhysicalBlock(nn.Module):
    def __init__(self, native_block, write_gain_init=1.5):
        super().__init__()
        self.native = copy.deepcopy(native_block).float().requires_grad_(True)
        # IT3-style private semantic response: copy this depth's text attention
        # and normalization as independent trainable parameters. The backbone
        # text path stays frozen; its Q/K still anchor request-to-C association.
        self.native.ffn[2].bias.requires_grad_(False)
        self.conditioning = GroundedCondition(native_block.cross_attn)
        width = native_block.dim
        self.query_update = nn.Linear(width, width, bias=False)
        self.key_update = nn.Linear(width, width, bias=False)
        self.read_norm = nn.LayerNorm(width, bias=False)
        # An additional local relation edit. Values are actual video features,
        # not language/P multipliers. Full width, no latent bottleneck.
        self.local_output = nn.Linear(width, width, bias=False)
        self.output = nn.Linear(width, width, bias=False)
        nn.init.eye_(self.output.weight)
        for layer in (self.query_update, self.key_update, self.local_output):
            nn.init.zeros_(layer.weight)
        self.write_gain = nn.Parameter(torch.tensor(float(write_gain_init)))

    def _execute(self, state, native_mod, lengths, grid, freqs, text_delta,
                 read_c=None, local_c=None, local_enabled=True, *,
                 native_attention, native_norm, context, text_reuse=False,
                 text_frozen=False):
        block = self.native
        shift, scale, gate, ff_shift, ff_scale, ff_gate = (
            block.modulation.unsqueeze(0) + native_mod.float()).unbind(2)
        normalized = block.norm1(state).float() * (1 + scale) + shift
        attention = block.self_attn
        base_query, base_key = attention.q(normalized), attention.k(normalized)
        query, key = base_query, base_key
        if read_c is not None:
            query = query+self.query_update(read_c)
            key = key+self.key_update(read_c)
        batch, length, width = state.shape
        heads, dim = attention.num_heads, attention.head_dim
        query = attention.norm_q(query).reshape(batch, length, heads, dim)
        key = attention.norm_k(key).reshape(batch, length, heads, dim)
        value = attention.v(normalized)
        from wan.modules.model import flash_attention, rope_apply
        query, key = rope_apply(query, grid, freqs), rope_apply(key, grid, freqs)
        attended = flash_attention(
            q=query, k=key,
            v=value.reshape(batch, length, heads, dim),
            k_lens=lengths, window_size=attention.window_size).flatten(2)
        if local_c is not None and local_enabled:
            # The global physical interaction remains the effective IT3
            # value-off computation. Original-request association only informs
            # this added local read; it cannot dilute the global physical read.
            local_query = base_query+self.query_update(local_c)
            local_key = base_key+self.key_update(local_c)
            q0 = attention.norm_q(base_query).reshape(batch, length, heads, dim)
            k0 = attention.norm_k(base_key).reshape(batch, length, heads, dim)
            qc = attention.norm_q(local_query).reshape(batch, length, heads, dim)
            kc = attention.norm_k(local_key).reshape(batch, length, heads, dim)
            q0, k0 = rope_apply(q0, grid, freqs), rope_apply(k0, grid, freqs)
            qc, kc = rope_apply(qc, grid, freqs), rope_apply(kc, grid, freqs)
            visual = value.reshape(batch, length, heads, dim)
            local_change = (spatial_attention(qc, kc, visual, grid)
                            - spatial_attention(q0, k0, visual, grid))
            attended = attended+self.local_output(local_change)
        state = state.float()+attention.o(attended).float()*gate
        if text_reuse:
            # Paired intervention: the preceding IT5 output-sharing proposal.
            state = state+text_delta
        elif text_frozen:
            # Paired intervention: restore the v19 frozen-parameter response.
            state = state+native_attention(native_norm(state), context, None)
        else:
            state = state+block.cross_attn(block.norm3(state), context, None)
        ffn_input = block.norm2(state).float()*(1+ff_scale)+ff_shift
        return state+block.ffn(ffn_input).float()*ff_gate, None

    def forward(self, state, read_state, text_delta, native_mod,
                lengths, grid, freqs, context, text_mask, native_attention,
                native_norm, route, execute, groups, *,
                mode="normal", source_present=True):
        if mode not in ("normal", "off", "local_off", "request_off", "text_reuse", "text_frozen"):
            raise ValueError(mode)
        state = state.float()
        if mode == "off" or not source_present:
            return torch.zeros_like(state), None
        direct, associated = self.conditioning(
            read_state, route, execute, native_attention, context, text_mask, groups)
        if mode == "request_off":
            associated = torch.zeros_like(associated)
        read_c = self.read_norm(direct)
        local_c = self.read_norm(direct+associated)
        text_args = dict(native_attention=native_attention, native_norm=native_norm,
                         context=context, text_reuse=mode == "text_reuse",
                         text_frozen=mode == "text_frozen")
        reference, _ = self._execute(state, native_mod, lengths, grid, freqs, text_delta,
                                     **text_args)
        conditioned, _ = self._execute(
            state, native_mod, lengths, grid, freqs, text_delta, read_c,
            local_c, local_enabled=mode != "local_off",
            **text_args)
        return self.write_gain*self.output(conditioned-reference), None
