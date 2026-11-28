"""Read complete reasoning through independent same-depth Wan projections.

The Qwen word features provide addresses. The physical enhancement supplies
the content used with the corresponding native reasoning word. V and O are
full-width, trainable copies of this Wan layer, without repeated native biases.
This is a reasoning reader, not an addition to the video's self-attention V.
"""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F


def trainable_weight_copy(projection):
    result = nn.Linear(projection.in_features, projection.out_features,
                       bias=False, device=projection.weight.device,
                       dtype=torch.float32)
    with torch.no_grad():
        result.weight.copy_(projection.weight)
    return result.requires_grad_(True)


class PhysicalReadingModule(nn.Module):
    """Every video position selects and uses actual reasoning-word content."""

    def __init__(self, native_block, qwen_width=4096):
        super().__init__()
        attention = native_block.cross_attn
        self.width = native_block.dim
        self.heads = attention.num_heads
        if self.width % self.heads:
            raise ValueError('Wan width must match its original attention heads')
        self.query_norm = copy.deepcopy(native_block.norm3).float().requires_grad_(True)
        for name in ('q', 'k', 'norm_q', 'norm_k'):
            module = copy.deepcopy(getattr(attention, name)).float().requires_grad_(True)
            setattr(self, name, module)
        self.v = trainable_weight_copy(attention.v)
        self.o = trainable_weight_copy(attention.o)
        self.key_update = nn.Linear(qwen_width, self.width, bias=False,
                                    device=attention.k.weight.device, dtype=torch.float32)
        self.content = nn.Linear(qwen_width, self.width, bias=False,
                                 device=attention.k.weight.device, dtype=torch.float32)
        self.time_query = nn.Linear(self.width, self.width, bias=False,
                                    device=attention.q.weight.device, dtype=torch.float32)
        for projection in (self.key_update, self.content, self.time_query):
            nn.init.zeros_(projection.weight)

    def _split(self, value):
        return value.unflatten(-1, (self.heads, self.width // self.heads)).transpose(1, 2)

    def execution_values(self, physical_content, native_words, *, native_value_weight=None):
        """Fuse the same word and its physical context BEFORE the learned V.

        This also equals V(N * (1 + E(C))) - V(N) with the same current,
        bias-free V. Evaluate its linear difference directly. E is the only
        initially-zero execution entry; V/O retain their native initialization.
        """
        with torch.autocast(physical_content.device.type, enabled=False):
            fused = native_words.float() * self.content(physical_content.float())
            if native_value_weight is not None:
                return F.linear(fused, native_value_weight.float(), bias=None)
            return self.v(fused)

    def forward(self, semantic, word_features, physical_content, native_words, *,
                time_encoding=None, mean_values=False, initial_vo=None,
                return_values=False, query_addition=None):
        tensors = (word_features, physical_content, native_words)
        if any(tensor.ndim != 3 for tensor in tensors) or semantic.ndim != 3:
            raise ValueError('Use full batched video and reasoning-word sequences')
        if (any(tensor.shape[:2] != word_features.shape[:2] for tensor in tensors)
                or word_features.shape[1] == 0
                or semantic.shape[0] != word_features.shape[0]
                or semantic.shape[-1] != self.width
                or native_words.shape[-1] != self.width):
            raise ValueError('Keep every complete reasoning word and its matching native value')
        if initial_vo is not None and self.training:
            raise ValueError('Restoring initial V/O is an inference control, not training')
        value_weight, output_weight = (None, None) if initial_vo is None else initial_vo
        with torch.autocast(semantic.device.type, enabled=False):
            normalized = self.query_norm(semantic.float())
            query = self.q(normalized)
            if query_addition is not None:
                if query_addition.shape != query.shape:
                    raise ValueError('A semantic coordinate must match the actual video query')
                query = query + query_addition.float()
            if time_encoding is not None:
                query = query + self.time_query(normalized * time_encoding.float())
            q = self._split(self.norm_q(query))
            key = native_words.float() + self.key_update(word_features.float())
            k = self._split(self.norm_k(self.k(key)))
            weights = (q @ k.transpose(-1, -2) / math.sqrt(self.width // self.heads)).softmax(-1)
            values = self.execution_values(physical_content, native_words,
                                          native_value_weight=value_weight)
            if mean_values:
                values = values.mean(1, keepdim=True).expand_as(values)
            mixed = (weights @ self._split(values)).transpose(1, 2).flatten(2)
            read = self.o(mixed) if output_weight is None else F.linear(
                mixed, output_weight.float(), bias=None)
        return (read, values) if return_values else read
