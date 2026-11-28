"""Source/video grounding and full-width conditional visual relation operators."""
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F


def unit_rms(value):
    return value.float()*torch.rsqrt(value.float().square().mean(-1, keepdim=True)+1e-6)


def native_block_with_read_state(block, state, native_mod, lengths, grid, freqs, context):
    """Exact native arithmetic; expose RAW post-text state before its FFN."""
    shift, scale, gate, ff_shift, ff_scale, ff_gate = (
        block.modulation.unsqueeze(0)+native_mod.float()).unbind(2)
    attended = block.self_attn(block.norm1(state).float()*(1+scale)+shift,
                               lengths, grid, freqs)
    state = state.float()+attended.float()*gate
    state = state+block.cross_attn(block.norm3(state), context, None)
    semantic_state = state
    result = state+block.ffn(block.norm2(state).float()*(1+ff_scale)+ff_shift).float()*ff_gate
    return result, semantic_state


class GroundedCondition(nn.Module):
    def __init__(self, native_attention, native_norm):
        super().__init__()
        self.width, self.heads = native_attention.dim, native_attention.num_heads
        self.head_dim = self.width//self.heads
        self.video_norm = copy.deepcopy(native_norm).float().requires_grad_(True)
        self.query = copy.deepcopy(native_attention.q).float().requires_grad_(True)
        self.query_norm = copy.deepcopy(native_attention.norm_q).float().requires_grad_(True)
        self.key_norm = copy.deepcopy(native_attention.norm_k).float().requires_grad_(True)
        self.key = nn.Linear(self.width, self.width, bias=False)
        self.value = nn.Linear(self.width, self.width, bias=False)
        with torch.no_grad():
            self.key.weight.copy_(native_attention.k.weight)
            self.value.weight.copy_(native_attention.v.weight)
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
        weights = score.softmax(-1)
        content = execute
        if context_enabled:
            visual = self.split(unit_rms(state))
            # No temporal pooling: every video token participates in this read.
            back = score.transpose(-1, -2).softmax(-1)@(visual-visual.mean(2, keepdim=True))
            joint = (self.content_context(self.content_norm(execute))
                     + self.video_context(self.merge(back)))
            content = execute+self.context_output(F.silu(joint))
        values = self.split(self.value(content))
        return self.merge(weights.to(values.dtype)@values)


class GroundedPhysicalBlock(nn.Module):
    def __init__(self, native_block, write_gain_init=1.5):
        super().__init__()
        self.native = copy.deepcopy(native_block).float().requires_grad_(True)
        # This output bias cancels exactly between the two shared FFN calls.
        self.native.ffn[2].bias.requires_grad_(False)
        self.conditioning = GroundedCondition(native_block.cross_attn, native_block.norm3)
        width = native_block.dim
        self.query_update = nn.Linear(width, width, bias=False)
        self.key_update = nn.Linear(width, width, bias=False)
        self.query_mixing = nn.Linear(width, width, bias=False)
        self.key_mixing = nn.Linear(width, width, bias=False)
        self.read_norm = nn.LayerNorm(width, bias=False)
        nn.init.zeros_(self.query_update.weight)
        nn.init.zeros_(self.key_update.weight)
        nn.init.eye_(self.query_mixing.weight)
        nn.init.eye_(self.key_mixing.weight)
        self.write_gain = nn.Parameter(torch.tensor(float(write_gain_init)))

    def condition_operators(self, query, key, read):
        # A shared law can change DIFFERENT interactions for different visual
        # states. It is not a common additive Q/K offset.
        return (query+self.query_mixing(query*self.query_update(read)),
                key+self.key_mixing(key*self.key_update(read)))

    def _execute(self, state, native_mod, lengths, grid, freqs, context, read=None):
        block = self.native
        shift, scale, gate, ff_shift, ff_scale, ff_gate = (
            block.modulation.unsqueeze(0)+native_mod.float()).unbind(2)
        normalized = block.norm1(state).float()*(1+scale)+shift
        attention = block.self_attn
        query, key = attention.q(normalized), attention.k(normalized)
        if read is not None:
            query, key = self.condition_operators(query, key, read)
        batch, length, width = state.shape
        shape = (batch, length, attention.num_heads, attention.head_dim)
        query, key = attention.norm_q(query).reshape(shape), attention.norm_k(key).reshape(shape)
        value = attention.v(normalized).reshape(shape)
        from wan.modules.model import flash_attention, rope_apply
        query, key = rope_apply(query, grid, freqs), rope_apply(key, grid, freqs)
        attended = flash_attention(q=query, k=key, v=value, k_lens=lengths,
                                    window_size=attention.window_size).flatten(2)
        state = state.float()+attention.o(attended).float()*gate
        state = state+block.cross_attn(block.norm3(state), context, None)
        return state+block.ffn(block.norm2(state).float()*(1+ff_scale)+ff_shift).float()*ff_gate

    def forward(self, state, semantic_state, native_mod, lengths, grid, freqs,
                context, route, execute, *, mode='normal', source_present=True):
        if mode not in ('normal', 'off', 'context_off'):
            raise ValueError(mode)
        state = state.float()
        if mode == 'off' or not source_present:
            return torch.zeros_like(state), None
        read = self.read_norm(self.conditioning(semantic_state, route, execute,
                                                context_enabled=mode != 'context_off'))
        reference = self._execute(state, native_mod, lengths, grid, freqs, context)
        conditioned = self._execute(state, native_mod, lengths, grid, freqs, context, read)
        # The response is already in this native depth's feature space.
        return self.write_gain*(conditioned-reference), None
