"""Full-video physical reasoning executed through the native visual values.

The physical expert does not return a feature residual to add to the video.
It controls a second visual read. Both reads use EXACTLY the same native V;
their convex mixture passes through the native O and FFN. Native text is read
once from the unmodified native self-attention state.
"""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F


def unit_rms(value):
    value = value.float()
    return value*torch.rsqrt(value.square().mean(-1, keepdim=True)+1e-6)


def native_block_with_read_state(block, state, native_mod, lengths, grid, freqs, context):
    shift, scale, gate, ff_shift, ff_scale, ff_gate = (
        block.modulation.unsqueeze(0)+native_mod.float()).unbind(2)
    attended = block.self_attn(block.norm1(state).float()*(1+scale)+shift,
                               lengths, grid, freqs)
    state = state.float()+attended.float()*gate
    state = state+block.cross_attn(block.norm3(state), context, None)
    semantic_state = state
    state = state+block.ffn(block.norm2(state).float()*(1+ff_scale)+ff_shift).float()*ff_gate
    return state, semantic_state


class GroundedCondition(nn.Module):
    """Source-valued C, with whole-video context in the same matching space."""
    def __init__(self, native_attention, video_norm):
        super().__init__()
        self.width = native_attention.dim
        self.heads = native_attention.num_heads
        self.head_dim = self.width//self.heads
        self.video_norm = copy.deepcopy(video_norm).float().requires_grad_(True)
        self.query = copy.deepcopy(native_attention.q).float().requires_grad_(True)
        self.key = nn.Linear(self.width, self.width, bias=False)
        self.value = nn.Linear(self.width, self.width, bias=False)
        with torch.no_grad():
            self.key.weight.copy_(native_attention.k.weight)
            self.value.weight.copy_(native_attention.v.weight)
        self.query_norm = copy.deepcopy(native_attention.norm_q).float().requires_grad_(True)
        self.key_norm = copy.deepcopy(native_attention.norm_k).float().requires_grad_(True)
        self.content_norm = nn.LayerNorm(self.width, bias=False)
        self.content_context = nn.Linear(self.width, self.width, bias=False)
        self.video_context = nn.Linear(self.width, self.width, bias=False)
        self.context_output = nn.Linear(self.width, self.width, bias=False)
        nn.init.eye_(self.content_context.weight)
        nn.init.eye_(self.video_context.weight)
        nn.init.zeros_(self.context_output.weight)

    def split(self, value):
        return value.unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)

    def merge(self, value):
        return value.transpose(1, 2).flatten(2)

    def forward(self, semantic_state, route, execute, *, context_enabled=True):
        state = self.video_norm(semantic_state)
        query = self.split(self.query_norm(self.query(state))).float()
        key = self.split(self.key_norm(self.key(route))).float()
        score = query@key.transpose(-1, -2)/math.sqrt(self.head_dim)
        content = execute
        if context_enabled:
            visual = self.split(unit_rms(state))
            back = score.transpose(-1, -2).softmax(-1)@(visual-visual.mean(2, keepdim=True))
            joint = (self.content_context(self.content_norm(execute))
                     + self.video_context(self.merge(back)))
            content = execute+self.context_output(F.silu(joint))
        values = self.split(self.value(content))
        return self.merge(score.softmax(-1).to(values.dtype)@values)


class GroundedPhysicalBlock(nn.Module):
    """One full physical expert; two reads of the same native visual values.

There is no conditioned-minus-reference block execution, no learned output
rotation, and no C-derived addition to the visual values. The physical expert
still has independent trainable full-width Q/K/V/O, text attention and FFN.
Its output determines physical Q/K and the per-position/head read mixture.
"""
    def __init__(self, native_block):
        super().__init__()
        self.native = copy.deepcopy(native_block).float().requires_grad_(True)
        self.conditioning = GroundedCondition(native_block.cross_attn, native_block.norm3)
        width = native_block.dim
        attention = native_block.self_attn
        self.condition_input = copy.deepcopy(native_block.cross_attn.o).float().requires_grad_(True)
        self.read_norm = nn.LayerNorm(width, bias=False)
        self.expert_norm = nn.LayerNorm(width, bias=False)
        self.query_base = copy.deepcopy(attention.q).float().requires_grad_(True)
        self.key_base = copy.deepcopy(attention.k).float().requires_grad_(True)
        self.query_norm = copy.deepcopy(attention.norm_q).float().requires_grad_(True)
        self.key_norm = copy.deepcopy(attention.norm_k).float().requires_grad_(True)
        self.query_update = nn.Linear(width, width, bias=False)
        self.key_update = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.query_update.weight)
        nn.init.zeros_(self.key_update.weight)
        self.mix_norm = nn.LayerNorm(width, bias=False)
        self.mix_visual = nn.Linear(width, width, bias=False)
        self.mix_physical = nn.Linear(width, width, bias=False)
        self.mix_output = nn.Linear(width, attention.num_heads, bias=False)
        nn.init.eye_(self.mix_visual.weight)
        nn.init.eye_(self.mix_physical.weight)
        nn.init.zeros_(self.mix_output.weight)
        # Head count here is the number of mixing coefficients, not a smaller
        # physical embedding: every physical/visual representation stays full width.

    @staticmethod
    def blend(native_read, physical_read, coefficient):
        return (1-coefficient)*native_read+coefficient*physical_read

    def forward(self, main, state, native_mod, lengths, grid, freqs,
                context, route, execute, *, mode='normal', source_present=True):
        if mode not in ('normal', 'off', 'context_off'):
            raise ValueError(mode)
        if mode == 'off' or not source_present:
            return main(state, native_mod, lengths, grid, freqs, context, None), None
        from wan.modules.model import flash_attention, rope_apply
        shift, scale, gate, ff_shift, ff_scale, ff_gate = (
            main.modulation.unsqueeze(0)+native_mod.float()).unbind(2)
        normalized = main.norm1(state).float()*(1+scale)+shift
        attention = main.self_attn
        shape = (*state.shape[:2], attention.num_heads, attention.head_dim)
        query = attention.norm_q(attention.q(normalized)).reshape(shape)
        key = attention.norm_k(attention.k(normalized)).reshape(shape)
        values = attention.v(normalized).reshape(shape)
        native_read = flash_attention(
            q=rope_apply(query, grid, freqs), k=rope_apply(key, grid, freqs), v=values,
            k_lens=lengths, window_size=attention.window_size)
        native_update = attention.o(native_read.flatten(2)).float()*gate
        native_attention_state = state.float()+native_update
        # The main native text attention is evaluated ONCE and before any
        # replacement of the visual read, retaining the original text allocation.
        text_update = main.cross_attn(main.norm3(native_attention_state), context, None)
        semantic_state = native_attention_state+text_update
        read = self.read_norm(self.conditioning(
            semantic_state, route, execute, context_enabled=mode != 'context_off'))
        # The full expert may transform physical/video information freely here;
        # these hidden values never become the main generator's visual V.
        expert_input = state.float()+self.condition_input(read)
        expert = self.native(expert_input, native_mod, lengths, grid, freqs, context, None)
        expert = self.expert_norm(expert)
        physical_query = self.query_norm(
            self.query_base(normalized)+self.query_update(expert)).reshape(shape)
        physical_key = self.key_norm(
            self.key_base(normalized)+self.key_update(expert)).reshape(shape)
        physical_read = flash_attention(
            q=rope_apply(physical_query, grid, freqs),
            k=rope_apply(physical_key, grid, freqs),
            v=values, k_lens=lengths, window_size=attention.window_size)
        coefficient = self.mix_output(F.silu(
            self.mix_visual(self.mix_norm(semantic_state))+self.mix_physical(expert)))
        coefficient = coefficient.sigmoid().unsqueeze(-1).to(native_read.dtype)
        mixed = self.blend(native_read, physical_read, coefficient)
        mixed_update = attention.o(mixed.flatten(2)).float()*gate
        combined = state.float()+mixed_update+text_update
        output = combined+main.ffn(
            main.norm2(combined).float()*(1+ff_scale)+ff_shift).float()*ff_gate
        # Diagnostic only: this difference is NEVER added to the video.
        attention_change = mixed_update-native_update
        return output, attention_change
