"""R20IT3 shared/specific C conditioning with full Q/K/V physical execution.

R20IT2 changed only self-attention Q/K through a raw-word PWCA path; V remained
the native video value and the measured residual write stayed at 2.4-4.2% of
the video RMS.  The raw-word PWCA is removed here: the complete native
reasoning words already reach the physical block through the source-valued C
anchor and the native caption cross-attention, so the separate frozen-word K/V
path duplicated an existing condition.  Instead, C conditions Q, K and V.

The C read keeps the exact R20FT base read (route K, execute V, zero-init
video-to-C binding).  Two additional full-width zero-initialized projections
read only the slot-centred, unit-RMS components of route/execute, so the
input-specific content is not swamped by the 87% slot-mean energy.  All new
paths start at zero: the initial physical residual remains exactly native.
"""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F


def unit_rms(value):
    value = value.float()
    return value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6)


def native_block_with_read_state(block, state, native_mod, lengths, grid, freqs, context):
    """Original Wan arithmetic, exposing its actual text-attention query input."""
    shift, scale, gate, ff_shift, ff_scale, ff_gate = (
        block.modulation.unsqueeze(0) + native_mod.float()).unbind(2)
    attended = block.self_attn(block.norm1(state).float() * (1 + scale) + shift,
                               lengths, grid, freqs)
    state = state.float() + attended.float() * gate
    read_state = block.norm3(state)
    state = state + block.cross_attn(read_state, context, None)
    state = state + block.ffn(block.norm2(state).float() * (1 + ff_scale)
                              + ff_shift).float() * ff_gate
    return state, read_state


class GroundedCondition(nn.Module):
    """Private full-width source-C read at the actual current video state.

    The base read is exactly R20IT2's R20FT read.  The specific path is a
    separate zero-initialized full-width residual on the K and V inputs,
    computed from the unit-RMS slot-centred C values.  It does not remove the
    shared prior; it gives the specific content its own addressable path.
    """
    def __init__(self, native_attention):
        super().__init__()
        self.width = native_attention.dim
        self.heads = native_attention.num_heads
        self.head_dim = self.width // self.heads
        self.query = copy.deepcopy(native_attention.q).float().requires_grad_(True)
        self.key = nn.Linear(self.width, self.width, bias=False)
        self.value = nn.Linear(self.width, self.width, bias=False)
        with torch.no_grad():
            self.key.weight.copy_(native_attention.k.weight)
            self.value.weight.copy_(native_attention.v.weight)
        self.query_norm = copy.deepcopy(native_attention.norm_q).float().requires_grad_(True)
        self.key_norm = copy.deepcopy(native_attention.norm_k).float().requires_grad_(True)
        # Exact R20FT C branch: zero-initialised video-to-C binding.  This is
        # part of the C execution value, not a state residual on the video.
        self.video_to_content = nn.Linear(self.width, self.width, bias=False)
        nn.init.zeros_(self.video_to_content.weight)
        # Slot-centred specific-content residuals.  Both are zero at start.
        self.specific_key = nn.Linear(self.width, self.width, bias=False)
        self.specific_value = nn.Linear(self.width, self.width, bias=False)
        nn.init.zeros_(self.specific_key.weight)
        nn.init.zeros_(self.specific_value.weight)

    def split(self, value):
        return value.reshape(value.shape[0], value.shape[1], self.heads,
                             self.head_dim).transpose(1, 2)

    def forward(self, native_state, route, execute, *, source_present=True,
                video_binding=True, specific=True):
        route_shared = route.mean(1, keepdim=True)
        route_specific = route-route_shared
        execute_shared = execute.mean(1, keepdim=True)
        execute_specific = execute-execute_shared
        query = self.split(self.query_norm(self.query(native_state))).float()
        key = self.key(route)
        if specific:
            key = key+self.specific_key(unit_rms(route_specific))
        key = self.split(self.key_norm(key)).float()
        score = query @ key.transpose(-2, -1) / math.sqrt(self.head_dim)
        grounded = execute
        if specific:
            grounded = grounded+self.specific_value(unit_rms(execute_specific))
        if video_binding:
            video = self.split(unit_rms(native_state))
            back_read = (score.transpose(-1, -2).softmax(-1)
                         @ (video - video.mean(2, keepdim=True)))
            back_read = back_read.transpose(1, 2).flatten(2)
            grounded = grounded+self.video_to_content(back_read)
        values = self.split(self.value(grounded))
        read = score.softmax(-1).to(values.dtype) @ values
        if not source_present:
            read = read * 0
        return read.transpose(1, 2).flatten(2)


class GroundedPhysicalBlock(nn.Module):
    """R20FT C branch plus full Q/K/V state-conditioned physical execution.

    The physical block is a per-depth copy of the official Wan block.  Its
    self-attention Q/K receive zero-initialized full-width C corrections and
    V receives a separate zero-initialized full-width C correction, so C can
    change the content of the physical response rather than only reweight
    native video values.  The residual is the difference between the
    conditioned and the exact reference execution, scaled by a trainable
    per-site gain initialized at 1.5 to address the measured 2.4-4.2% write.
    """
    def __init__(self, native_block, write_gain_init=1.5):
        super().__init__()
        self.native = copy.deepcopy(native_block).float().requires_grad_(True)
        self.native.ffn[2].bias.requires_grad_(False)
        self.conditioning = GroundedCondition(native_block.cross_attn)
        width = native_block.dim
        self.query_update = nn.Linear(width, width, bias=False)
        self.key_update = nn.Linear(width, width, bias=False)
        self.value_update = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.query_update.weight)
        nn.init.zeros_(self.key_update.weight)
        nn.init.zeros_(self.value_update.weight)
        # No bias: a zero C read must stay exactly zero, including the
        # source-present zero-anchor training arms.
        self.read_norm = nn.LayerNorm(width, bias=False)
        self.output = nn.Linear(width, width, bias=False)
        nn.init.eye_(self.output.weight)
        if not write_gain_init > 0:
            raise ValueError('write_gain_init must be positive')
        self.write_gain = nn.Parameter(torch.tensor(float(write_gain_init)))

    def _execute(self, state, native_mod, lengths, grid, freqs, context,
                 read_c, mode='normal'):
        block = self.native
        shift, scale, gate, ff_shift, ff_scale, ff_gate = (
            block.modulation.unsqueeze(0) + native_mod.float()).unbind(2)
        normalized = block.norm1(state).float() * (1 + scale) + shift
        attention = block.self_attn
        query, key = attention.q(normalized), attention.k(normalized)
        if read_c is not None:
            query = query+self.query_update(read_c)
            key = key+self.key_update(read_c)
        batch, length, _ = state.shape
        heads, dim = attention.num_heads, attention.head_dim
        query = attention.norm_q(query).reshape(batch, length, heads, dim)
        key = attention.norm_k(key).reshape(batch, length, heads, dim)
        value = attention.v(normalized)
        if read_c is not None and mode != 'value_off':
            value = value+self.value_update(read_c)
        value = value.reshape(batch, length, heads, dim)
        from wan.modules.model import flash_attention, rope_apply
        attended = flash_attention(q=rope_apply(query, grid, freqs),
                                   k=rope_apply(key, grid, freqs), v=value,
                                   k_lens=lengths, window_size=attention.window_size)
        state = state.float() + attention.o(attended.flatten(2)).float() * gate
        state = state + block.cross_attn(block.norm3(state), context, None)
        ffn_input = block.norm2(state).float() * (1 + ff_scale) + ff_shift
        state = state + block.ffn(ffn_input).float() * ff_gate
        return state

    def forward(self, state, native_read_state, native_mod, lengths, grid, freqs,
                context, route, execute, *, mode='normal', source_present=True):
        if mode not in ('normal', 'off', 'specific_off', 'value_off'):
            raise ValueError(mode)
        state = state.float()
        if mode == 'off' or not source_present:
            return state.new_zeros(state.shape)
        read_c = self.conditioning(
            native_read_state, route, execute, source_present=True,
            specific=mode != 'specific_off')
        read_c = self.read_norm(read_c)
        reference = self._execute(state, native_mod, lengths, grid, freqs,
                                  context, None, mode)
        conditioned = self._execute(state, native_mod, lengths, grid, freqs,
                                    context, read_c, mode)
        return self.write_gain*self.output(conditioned-reference)
