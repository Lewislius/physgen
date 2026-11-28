"""Each reasoning word reads actual related words with MQ-conditioned scores.

MQ states supply addresses, never values. Each Wan depth owns independent
trainable copies of the source attention projections; the Qwen itself stays
frozen. Both reading steps keep Qwen's original grouped-query head layout.
"""
import copy
import math

import torch
from torch import nn

from .physics_reading import trainable_weight_copy


class PhysicalEnhancementModule(nn.Module):
    def __init__(self, source_layer):
        super().__init__()
        attention = source_layer.self_attn
        self.width = attention.q_proj.in_features
        self.head_dim = attention.head_dim
        self.heads = attention.q_proj.out_features // self.head_dim
        self.kv_heads = attention.k_proj.out_features // self.head_dim
        if (self.heads % self.kv_heads
                or attention.q_proj.out_features != self.width
                or attention.v_proj.out_features != self.kv_heads * self.head_dim
                or attention.o_proj.in_features != self.width):
            raise ValueError('Keep the actual source model GQA dimensions')
        self.groups = self.heads // self.kv_heads
        self.norm = copy.deepcopy(source_layer.input_layernorm).float().requires_grad_(True)
        self.q_norm = copy.deepcopy(attention.q_norm).float().requires_grad_(True)
        self.k_norm = copy.deepcopy(attention.k_norm).float().requires_grad_(True)
        self.q = trainable_weight_copy(attention.q_proj)
        self.k = trainable_weight_copy(attention.k_proj)
        self.v = trainable_weight_copy(attention.v_proj)
        self.o = trainable_weight_copy(attention.o_proj)

    def _query(self, features):
        q = self.q(features).unflatten(-1, (self.heads, self.head_dim))
        return self.q_norm(q).transpose(1, 2)

    def _key(self, features):
        k = self.k(features).unflatten(-1, (self.kv_heads, self.head_dim))
        k = self.k_norm(k).transpose(1, 2)
        return k.repeat_interleave(self.groups, dim=1)

    def _value(self, words):
        v = self.v(words).unflatten(-1, (self.kv_heads, self.head_dim)).transpose(1, 2)
        return v.repeat_interleave(self.groups, dim=1)

    def forward(self, words, mq_states, *, return_attention=False):
        if (words.ndim != 3 or mq_states.ndim != 3
                or words.shape[0] != mq_states.shape[0]
                or words.shape[1] == 0 or mq_states.shape[1] == 0
                or words.shape[-1] != self.width
                or mq_states.shape[-1] != self.width):
            raise ValueError('Keep complete full-width reasoning words and MQ states')
        with torch.autocast(words.device.type, enabled=False):
            if words.shape[1] < 2:
                raise ValueError('A full physical explanation needs at least two actual words')
            original_words = words.float()
            w = self.norm(original_words)
            mq = self.norm(mq_states.float())
            # Standard GQA repetition maps eight K/V groups onto 32 Q heads
            # for the official source. No head averaging or new bottleneck.
            qw, kw, qm, km = self._query(w), self._key(w), self._query(mq), self._key(mq)
            word_to_mq = (qw @ km.transpose(-1,-2) / math.sqrt(self.head_dim)).softmax(-1)
            mq_to_words = qm @ kw.transpose(-1,-2) / math.sqrt(self.head_dim)
            relation_scores = word_to_mq @ mq_to_words
            logits = qw @ kw.transpose(-1,-2) / math.sqrt(self.head_dim) + relation_scores
            # This module supplies OTHER-word context; the same-word native
            # identity is supplied separately by the physical reader. Values
            # stay actual complete R words, never learned MQ residuals/FFNs.
            same_word = torch.eye(words.shape[1],device=words.device,dtype=torch.bool)
            select_words = logits.masked_fill(same_word,float('-inf')).softmax(-1)
            physical = self.o((select_words @ self._value(w)).transpose(1,2).flatten(2))
            addresses = original_words + physical
        # Only physical enters the reader's execution-value projection.
        # The complete word residual is retained in addresses, never bypassed
        # into the content input. MQ residuals/FFN outputs never become V.
        if return_attention:
            return addresses, physical, dict(word_to_mq=word_to_mq,
                mq_to_word_logits=mq_to_words, actual_word_attention=select_words)
        return addresses, physical
