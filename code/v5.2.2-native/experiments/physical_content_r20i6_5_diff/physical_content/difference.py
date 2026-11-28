"""A matched-depth physical Wan block whose write is the source-dependent difference.

The same physical block is evaluated with and without the source condition.
Subtracting its two gaps to the native Wan output removes unconditional drift
of the trainable copy. Both Q/K and the local FFN operand can carry physics.
"""
import copy

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class DifferentialPhysicalBlock(nn.Module):
    def __init__(self, native_block, *, initial_gain=0.2):
        super().__init__()
        self.block = copy.deepcopy(native_block).float().requires_grad_(True)
        width = native_block.dim
        self.query_update = nn.Linear(width, width, bias=False)
        self.key_update = nn.Linear(width, width, bias=False)
        self.condition = nn.Linear(width, width, bias=False)
        self.visual = nn.Linear(3 * width, width, bias=False)
        self.ffn_update = nn.Linear(width, width, bias=False)
        for layer in (self.query_update, self.key_update, self.ffn_update):
            nn.init.zeros_(layer.weight)
        self.write_gain = nn.Parameter(torch.tensor(float(initial_gain)))

    def execute(self, state, modulation, lengths, grid, freqs, context,
                read=None, local=None, local_interaction=None):
        from wan.modules.model import flash_attention, rope_apply

        block = self.block
        shift, scale, gate, fs, fc, fg = (block.modulation.unsqueeze(0) + modulation.float()).unbind(2)
        features = block.norm1(state).float() * (1 + scale) + shift
        attention = block.self_attn
        query, key = attention.q(features), attention.k(features)
        if read is not None:
            query = query + self.query_update(read)
            key = key + self.key_update(read)
        batch, tokens, _ = state.shape
        shape = (batch, tokens, attention.num_heads, attention.head_dim)
        query = attention.norm_q(query).reshape(shape)
        key = attention.norm_k(key).reshape(shape)
        value = attention.v(features).reshape(shape)
        attended = flash_attention(
            q=rope_apply(query, grid, freqs), k=rope_apply(key, grid, freqs),
            v=value, k_lens=lengths, window_size=attention.window_size)
        current = state.float() + attention.o(attended.flatten(2)).float() * gate
        current = current + block.cross_attn(block.norm3(current), context, None)
        features = block.norm2(current).float() * (1 + fc) + fs
        if read is not None:
            interaction = F.silu(self.condition(read)) * F.gelu(
                self.visual(torch.cat((features, local, local_interaction), dim=-1)))
            features = features + self.ffn_update(interaction)
        return current + block.ffn(features).float() * fg

    def forward(self, state, native_output, modulation, lengths, grid, freqs,
                context, read, local, local_interaction):
        if read.shape != state.shape or local.shape != state.shape or local_interaction.shape != state.shape:
            raise ValueError('The physical difference must preserve every video token and channel')
        reference = checkpoint(self.execute, state, modulation, lengths, grid, freqs,
                               context, use_reentrant=False)
        conditioned = checkpoint(self.execute, state, modulation, lengths, grid, freqs,
                                 context, read, local, local_interaction,
                                 use_reentrant=False)
        # This is (physical-conditioned - native-Wan) minus
        # (physical-unconditioned - native-Wan), so a trainable copy's generic
        # appearance drift is not interpreted as a physical effect.
        source_gap = conditioned - native_output
        neutral_gap = reference - native_output
        difference = source_gap - neutral_gap
        baseline = native_output.detach().square().mean().sqrt().clamp_min(1e-8)
        diagnostics = torch.stack((neutral_gap.detach().square().mean().sqrt() / baseline,
                                   difference.detach().square().mean().sqrt() / baseline))
        return self.write_gain * difference, diagnostics
