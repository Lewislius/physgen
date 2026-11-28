"""Source-grounded physical reads and destination-local visual execution."""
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
        source_read = self.merge(weights.to(source_values.dtype) @ source_values)
        video = self.split(unit_rms(read_state))
        back_read = score.transpose(-1, -2).softmax(-1) @ (video-video.mean(2, keepdim=True))
        grounded = source + self.video_to_content(self.merge(back_read))
        values = self.split(self.value(grounded))
        direct = self.merge(weights.to(values.dtype) @ values)
        associated = self.associate(read_state, native_attention, context, text_mask,
                                    groups, key, source_values)
        return direct, source_read, associated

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
        self.condition_norm = nn.LayerNorm(width, bias=False)
        self.condition_value = nn.Linear(width, width, bias=False)
        self.value_output = nn.Linear(width, width, bias=False)
        self.spatial_value = nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False)
        with torch.no_grad():
            self.spatial_value.weight.zero_()
            self.spatial_value.weight[:, 0, 1, 1] = 1
        self.process_value = nn.Linear(width, width, bias=False)
        self.output = nn.Linear(width, width, bias=False)
        nn.init.eye_(self.output.weight)
        for layer in (self.query_update, self.key_update, self.value_output):
            nn.init.zeros_(layer.weight)
        self.write_gain = nn.Parameter(torch.tensor(float(write_gain_init)))

    def _execute(self, state, native_mod, lengths, grid, freqs, text_delta,
                 read_c=None, execution=None, process_enabled=True, *,
                 native_attention, native_norm, context, text_reuse=False,
                 text_frozen=False):
        block = self.native
        shift, scale, gate, ff_shift, ff_scale, ff_gate = (
            block.modulation.unsqueeze(0) + native_mod.float()).unbind(2)
        normalized = block.norm1(state).float() * (1 + scale) + shift
        attention = block.self_attn
        query, key = attention.q(normalized), attention.k(normalized)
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
        process = None
        if execution is not None:
            if process_enabled:
                source_values = self.process_value(execution)
                contextual = flash_attention(
                    q=query, k=key, v=source_values.reshape(batch, length, heads, dim), k_lens=lengths,
                    window_size=attention.window_size).flatten(2)
                # Carry the complete local condition once. The video relation
                # contributes only its update relative to that local value.
                # Identical conditions everywhere, or an identity attention,
                # therefore add no duplicate common-content transformation.
                execution = execution+(contextual-source_values)
            execution = self.condition_norm(execution)
            # Supervise the exact normalized condition consumed below. Its
            # pre-norm scale/offset must not improve the auxiliary loss while
            # remaining invisible to generation.
            process = execution
            frames, height, columns = (int(v) for v in grid[0])
            local = value.reshape(batch*frames, height, columns, width).permute(0, 3, 1, 2)
            local = self.spatial_value(local).permute(0, 2, 3, 1).reshape(batch, length, width)
            basis = F.silu(attended+local)
            attended = attended+self.value_output(self.condition_value(execution)*basis)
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
        return state+block.ffn(ffn_input).float()*ff_gate, process

    def forward(self, state, read_state, text_delta, native_mod,
                lengths, grid, freqs, context, text_mask, native_attention,
                native_norm, route, execute, groups, *,
                mode="normal", source_present=True):
        if mode not in ("normal", "off", "value_off", "process_off", "request_off", "text_reuse", "text_frozen"):
            raise ValueError(mode)
        state = state.float()
        if mode == "off" or not source_present:
            return torch.zeros_like(state), None
        direct, source, associated = self.conditioning(
            read_state, route, execute, native_attention, context, text_mask, groups)
        if mode == "request_off":
            associated = torch.zeros_like(associated)
        execution = source+associated
        read_c = self.read_norm(direct)
        execution = self.read_norm(execution)
        text_args = dict(native_attention=native_attention, native_norm=native_norm,
                         context=context, text_reuse=mode == "text_reuse",
                         text_frozen=mode == "text_frozen")
        reference, _ = self._execute(state, native_mod, lengths, grid, freqs, text_delta,
                                     **text_args)
        conditioned, process = self._execute(
            state, native_mod, lengths, grid, freqs, text_delta, read_c,
            execution if mode != "value_off" else None, process_enabled=mode != "process_off",
            **text_args)
        return self.write_gain*self.output(conditioned-reference), process
