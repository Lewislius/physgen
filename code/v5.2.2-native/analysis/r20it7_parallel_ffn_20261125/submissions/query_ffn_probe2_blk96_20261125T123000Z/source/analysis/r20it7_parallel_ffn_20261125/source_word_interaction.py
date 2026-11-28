"""Same-word native semantic values times contextual Qwen content.

Reasoning rows only; no caption routing or video-neighbor value mixing.
This removes a source-only broadcast value path, not every semantic shortcut.
"""
import copy
import math
import torch
from torch import nn


def weight_copy(layer):
    result = nn.Linear(layer.in_features, layer.out_features, bias=False,
                       device=layer.weight.device, dtype=torch.float32)
    with torch.no_grad():
        result.weight.copy_(layer.weight)
    return result.requires_grad_(False)


class SourceWordInteraction(nn.Module):
    def __init__(self, native_block, qwen_width=4096):
        super().__init__()
        attention = native_block.cross_attn
        self.width, self.heads = native_block.dim, attention.num_heads
        self.query_norm = copy.deepcopy(native_block.norm3).float().requires_grad_(True)
        for name in ('q', 'k', 'norm_q', 'norm_k'):
            setattr(self, name, copy.deepcopy(getattr(attention, name)).float().requires_grad_(True))
        self.v, self.o = weight_copy(attention.v), weight_copy(attention.o)
        self.key_update = nn.Linear(qwen_width, self.width, bias=False,
                                    device=attention.k.weight.device, dtype=torch.float32)
        self.content = nn.Linear(qwen_width, self.width, bias=False,
                                 device=attention.k.weight.device, dtype=torch.float32)
        self.time_query = nn.Linear(self.width, self.width, bias=False,
                                    device=attention.q.weight.device, dtype=torch.float32)
        for layer in (self.key_update, self.content, self.time_query):
            nn.init.zeros_(layer.weight)

    def _split(self, value):
        return value.unflatten(-1, (self.heads, self.width // self.heads)).transpose(1, 2)

    def execution_values(self, qwen_words, native_words):
        # Excluding the native V bias avoids constant_bias * Qwen_content,
        # which would recreate an arbitrary source-only value component.
        # Mix before the nonlinear physical FFN, not a GELU for each word.
        with torch.autocast(qwen_words.device.type, enabled=False):
            return self.v(native_words.float()) * self.content(qwen_words.float())

    def forward(self, semantic, qwen_words, native_words, *, time_encoding=None,
                mean_values=False, return_values=False):
        if qwen_words.ndim != 3 or native_words.ndim != 3:
            raise ValueError('Use batched complete, word-aligned reasoning features')
        if qwen_words.shape[:2] != native_words.shape[:2] or native_words.shape[1] == 0:
            raise ValueError('Qwen/native words must correspond, with no request value rows')
        with torch.autocast(semantic.device.type, enabled=False):
            normalized = self.query_norm(semantic.float())
            query = self.q(normalized)
            if time_encoding is not None:
                query = query + self.time_query(normalized * time_encoding.float())
            q = self._split(self.norm_q(query))
            key = native_words.float() + self.key_update(qwen_words.float())
            k = self._split(self.norm_k(self.k(key)))
            weights = (q @ k.transpose(-1, -2)/math.sqrt(self.width//self.heads)).softmax(-1)
            values = self.execution_values(qwen_words, native_words)
            if mean_values:
                values = values.mean(1, keepdim=True).expand_as(values)
            read = self.o((weights @ self._split(values)).transpose(1, 2).flatten(2))
        return (read, values) if return_values else read
