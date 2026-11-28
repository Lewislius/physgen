"""Isolated native-interface candidate, not a production training revision.

The reference is the same reasoning's native word representation. It is not a
negative source or a teacher. Both attention reads stay in the gradient graph.
No claim of semantic identifiability or improved video quality is made here.
"""
import copy
import math

import torch
from torch import nn

from experiments.physical_content_r20i7.physical_content.source_response import (
    native_linear_no_bias, source_weight_copy, video_time_encoding,
)


def probability_difference(logp1, logp0):
    """exp(logp1)-exp(logp0), without overflow or near-equality cancellation.

    exp(logp0)*expm1(logp1-logp0) can yield 0*inf when attention
    changes its selected source. Here both expm1 arguments are nonpositive.
    Unlike sign/abs-based formulas, equality retains the correct derivatives.
    This is an algebraic evaluation, not an attention clamp or amplitude cap.
    """
    maximum = torch.maximum(logp1, logp0)
    return maximum.exp() * (torch.expm1(logp1-maximum) - torch.expm1(logp0-maximum))


class NativeConditionResponse(nn.Module):
    def __init__(self, native_block, source_width):
        super().__init__()
        attention = native_block.cross_attn
        self.width, self.heads = native_block.dim, attention.num_heads
        self.query_norm = copy.deepcopy(native_block.norm3).float().requires_grad_(True)
        for name in ('q', 'k', 'norm_q', 'norm_k'):
            setattr(self, name, copy.deepcopy(getattr(attention, name)).float().requires_grad_(True))
        self.v, self.o = source_weight_copy(attention.v), source_weight_copy(attention.o)
        self.source_update = nn.Linear(source_width, self.width, bias=False)
        self.time_query = nn.Linear(self.width, self.width, bias=False)
        nn.init.zeros_(self.source_update.weight)
        nn.init.zeros_(self.time_query.weight)

    def _split(self, tensor):
        return tensor.unflatten(-1, (self.heads, self.width // self.heads)).transpose(1, 2)

    def read_delta(self, query_state, native_words, source_words, *, encoding=None, mean_values=False):
        """A(N+E(R))-A(N), evaluated without subtracting two large V/O outputs.

        For p1=attention(N+E), p0=attention(N), the value difference is
        (p1-p0) V_weight(N) + p1 V_weight(E). The native V and O biases cancel.
        This decomposition retains the reference's input/parameter gradients.
        """
        if native_words.shape[:2] != source_words.shape[:2] or native_words.shape[1] == 0:
            raise ValueError('Each complete source word needs its corresponding native row')
        with torch.autocast(query_state.device.type, enabled=False):
            normalized = self.query_norm(query_state.float())
            query = self.q(normalized)
            if encoding is not None:
                query = query + self.time_query(normalized * encoding.float())
            q = self._split(self.norm_q(query))
            native_words = native_words.float()
            update = self.source_update(source_words.float())
            if mean_values:
                # Control: replace BOTH augmented and reference V sequences
                # by their own word means. Since probabilities sum to one,
                # their exact difference is O V(mean(E)); native means cancel.
                # This is still this sample's mean, not a dataset-wide value.
                return self.o(self.v(update.mean(1, keepdim=True))).expand_as(query_state)
            k0 = self._split(self.norm_k(self.k(native_words)))
            k1 = self._split(self.norm_k(self.k(native_words + update)))
            denominator = math.sqrt(self.width // self.heads)
            logp0 = (q @ k0.transpose(-1, -2) / denominator).log_softmax(-1)
            logp1 = (q @ k1.transpose(-1, -2) / denominator).log_softmax(-1)
            dp = probability_difference(logp1, logp0)
            value0 = self._split(self.v(native_words))
            value_update = self._split(self.v(update))
            heads = dp @ value0 + logp1.exp() @ value_update
            return self.o(heads.transpose(1, 2).flatten(2))

    def response(self, semantic, read, native_block, ffn_shift, ffn_scale,
                 ffn_gate, *, preactivation=None):
        """Route the condition through the native normalization/modulation.

        The native FFN output itself is computed by the caller in its normal
        precision. Reusing its preactivation makes zero-source initialization
        exact, including when the backbone uses autocast or nonzero LoRA.
        """
        with torch.autocast(semantic.device.type, enabled=False):
            original = native_block.norm2(semantic.float())
            conditioned = native_block.norm2(semantic.float() + read.float())
            visual = original * (1 + ffn_scale.float()) + ffn_shift.float()
            difference = (conditioned - original) * (1 + ffn_scale.float())
            up, activation, down = native_block.ffn
            if preactivation is None:
                preactivation = up(visual)
            change = native_linear_no_bias(difference, up)
            hidden = activation(preactivation.float() + change) - activation(preactivation.float())
            return native_linear_no_bias(hidden, down) * ffn_gate.float()

    def forward(self, query_state, semantic, native_words, source_words,
                native_block, ffn_shift, ffn_scale, ffn_gate,
                *, preactivation=None, grid=None, video_times=None, mean_values=False):
        encoding = None
        if video_times is not None:
            if grid is None or math.prod(grid) != query_state.shape[1]:
                raise ValueError('Actual video geometry is required for physical time coordinates')
            encoding = video_time_encoding(query_state, grid, video_times)
        read = self.read_delta(query_state, native_words, source_words, encoding=encoding, mean_values=mean_values)
        return self.response(semantic, read, native_block, ffn_shift, ffn_scale,
                             ffn_gate, preactivation=preactivation)
