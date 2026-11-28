"""Isolated no-MQ execution prototype; not part of the running experiment.

Concrete source content modulates a full native-initialized visual response.
The zero-content and zero-state contracts do not imply good video quality or
eliminate common-content shortcuts. Grounded relation extraction is separate.
"""
import copy

import torch
from torch import nn
from torch.nn import functional as F


def copy_weight_only(linear, *, trainable):
    result = nn.Linear(linear.in_features, linear.out_features, bias=False,
                       device=linear.weight.device, dtype=torch.float32)
    with torch.no_grad():
        result.weight.copy_(linear.weight)
    return result.requires_grad_(trainable)


class ReasoningExecutionValues(nn.Module):
    """One neutral interface on actual Qwen content, not a native-value base."""
    def __init__(self, native_block, source_width=4096):
        super().__init__()
        self.width = native_block.dim
        attention = native_block.cross_attn
        self.native_v = copy_weight_only(attention.v, trainable=False)
        self.native_o = copy_weight_only(attention.o, trainable=False)
        self.content = nn.Linear(source_width, self.width, bias=False,
                                 device=attention.v.weight.device, dtype=torch.float32)
        nn.init.zeros_(self.content.weight)

    def values(self, enhanced_reasoning, native_words):
        if enhanced_reasoning.ndim != 4 or native_words.ndim != 3:
            raise ValueError('Use B,T,L,QwenWidth content and B,L,WanWidth matching words')
        if (enhanced_reasoning.shape[0] != native_words.shape[0]
                or enhanced_reasoning.shape[2] != native_words.shape[1]):
            raise ValueError('Every execution value must retain its source-word correspondence')
        with torch.autocast(enhanced_reasoning.device.type, enabled=False):
            return self.native_v(native_words.float())[:, None] * self.content(enhanced_reasoning.float())

    def read(self, word_probabilities, enhanced_reasoning, native_words):
        # Probabilities are B,T,heads,spatial,L from the actual video-word
        # affinity. Do not replace them with a separate unconstrained reader.
        values = self.values(enhanced_reasoning, native_words)
        if word_probabilities.ndim != 5:
            raise ValueError('Expected B,T,heads,spatial,L attention probabilities')
        heads = word_probabilities.shape[2]
        if self.width % heads or word_probabilities.shape[:2] != values.shape[:2]:
            raise ValueError('Native full-width multihead geometry mismatch')
        if word_probabilities.shape[-1] != values.shape[2]:
            raise ValueError('Addresses and execution values must use the same complete source')
        with torch.autocast(values.device.type, enabled=False):
            split = values.unflatten(-1, (heads, self.width//heads)).transpose(2, 3)
            read = (word_probabilities.float() @ split).transpose(2, 3).flatten(-2)
            return self.native_o(read)


class NativeContentInteraction(nn.Module):
    """D([phi(U A(h))-phi(U A(0))] * M(m)) * native_ffn_gate.

    All visual matrices use independent copies of this layer's official Wan
    FFN before LoRA wrapping. M is nonzero and independent of U; only the
    upstream Qwen content projection starts at zero. Both current reference
    and changed responses remain differentiable. No output bias or extra gain
    can create an update at zero content.
    """
    def __init__(self, native_block):
        super().__init__()
        if not (isinstance(native_block.ffn[0], nn.Linear)
                and isinstance(native_block.ffn[2], nn.Linear)):
            raise TypeError('Initialize from official native FFN before installing LoRA')
        self.width = native_block.dim
        self.norm = copy.deepcopy(native_block.norm2).float().requires_grad_(True)
        self.up = copy.deepcopy(native_block.ffn[0]).float().requires_grad_(True)
        self.activation = copy.deepcopy(native_block.ffn[1])
        self.modulation = copy_weight_only(native_block.ffn[0], trainable=True)
        self.down = copy_weight_only(native_block.ffn[2], trainable=True)

    def forward(self, semantic, content, shift, scale, native_ffn_gate):
        if semantic.ndim != 3 or semantic.shape != content.shape or semantic.shape[-1] != self.width:
            raise ValueError('Use one full-width content read for each actual video token')
        with torch.autocast(semantic.device.type, enabled=False):
            h, m = semantic.float(), content.float()
            zero = h.new_zeros(h.shape[0], 1, self.width)
            norm_zero = self.norm(zero)
            norm_change = self.norm(h)-norm_zero
            reference = self.up(norm_zero*(1+scale.float())+shift.float())
            visual_change = F.linear(norm_change*(1+scale.float()), self.up.weight, bias=None)
            # Subtract in visual-state space, not in per-word nonlinear
            # responses. The eventual content operation remains linear in m.
            response = self.activation(reference+visual_change)-self.activation(reference)
            channels = self.modulation(m)
            return self.down(response*channels)*native_ffn_gate.float()
