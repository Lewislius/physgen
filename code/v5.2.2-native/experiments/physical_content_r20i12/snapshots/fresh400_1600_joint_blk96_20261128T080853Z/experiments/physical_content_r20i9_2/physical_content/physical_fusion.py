"""Align whole-explanation conditions with their original language carrier.

Original text rows identify matching native T5 values. They are storage
addresses, not individual physical causes. Whole-explanation conditions come
from the R-only enhancement module and never from request-context values.
"""
import copy

import torch
from torch import nn
from torch.nn import functional as F

from .physics_reading import PhysicalReadingModule, trainable_weight_copy


class PhysicalContentFusion(nn.Module):
    def __init__(self, source_layer):
        super().__init__()
        attention = source_layer.self_attn
        self.width = attention.q_proj.in_features
        self.head_dim = attention.head_dim
        self.heads = attention.q_proj.out_features // self.head_dim
        self.kv_heads = attention.k_proj.out_features // self.head_dim
        self.norm = copy.deepcopy(source_layer.input_layernorm).float().requires_grad_(True)
        self.q_norm = copy.deepcopy(attention.q_norm).float().requires_grad_(True)
        self.k_norm = copy.deepcopy(attention.k_norm).float().requires_grad_(True)
        self.q = trainable_weight_copy(attention.q_proj)
        self.k = trainable_weight_copy(attention.k_proj)
        self.v = trainable_weight_copy(attention.v_proj)
        self.o = trainable_weight_copy(attention.o_proj)
        if self.heads % self.kv_heads:
            raise ValueError('Keep the actual source GQA grouping')

    def forward(self, original_rows, explanation):
        if explanation.source_role != 'reasoning_only':
            raise ValueError('Source-video knowledge is not an instruction to generate its events')
        conditions = explanation.conditions
        if (original_rows.ndim != 3 or conditions.ndim != 3
                or original_rows.shape[0] != conditions.shape[0]
                or original_rows.shape[1] == 0
                or original_rows.shape[-1] != self.width
                or conditions.shape[-1] != self.width):
            raise ValueError('Keep original text addresses and whole-explanation conditions full-width')
        with torch.autocast(original_rows.device.type, enabled=False):
            original = original_rows.detach().float()
            query = self.q(self.norm(original)).unflatten(-1, (self.heads, self.head_dim))
            query = self.q_norm(query).transpose(1, 2)
            features = self.norm(conditions.float())
            key = self.k(features).unflatten(-1, (self.kv_heads, self.head_dim))
            key = self.k_norm(key).transpose(1, 2)
            value = self.v(features).unflatten(-1, (self.kv_heads, self.head_dim)).transpose(1, 2)
            selected = F.scaled_dot_product_attention(query, key, value, dropout_p=0.,
                is_causal=False, enable_gqa=self.heads != self.kv_heads)
            content = self.o(selected.transpose(1, 2).flatten(2))
        return original+content, content


class SemanticPhysicalReading(PhysicalReadingModule):
    """Contextual MQ provides query coordinates; execution V stays R-only."""
    def __init__(self, native_block, source_width):
        super().__init__(native_block, source_width)
        device = native_block.cross_attn.q.weight.device
        # Cross-model bridges are new full-width parameters, not falsely
        # claimed to be a matching pretrained Qwen/Wan projection.
        self.semantic_key = nn.Linear(source_width, self.width, bias=False,
            device=device, dtype=torch.float32)
        self.semantic_value = nn.Linear(source_width, self.width, bias=False,
            device=device, dtype=torch.float32)
        self.semantic_output = trainable_weight_copy(native_block.cross_attn.q)

    def forward(self, semantic, source_addresses, physical_content, native_words,
                semantic_conditions, **kwargs):
        if (semantic_conditions.ndim != 3
                or semantic_conditions.shape[:2] != (semantic.shape[0],64)
                or semantic_conditions.shape[-1] != self.semantic_key.in_features):
            raise ValueError('Use the separate contextual64 view only for query conditioning')
        with torch.autocast(semantic.device.type, enabled=False):
            query = self._split(self.norm_q(self.q(self.query_norm(semantic.float()))))
            features = F.layer_norm(semantic_conditions.float(), (semantic_conditions.shape[-1],))
            key = self._split(self.norm_k(self.semantic_key(features)))
            value = self._split(self.semantic_value(features))
            coordinates = F.scaled_dot_product_attention(query, key, value,
                dropout_p=0., is_causal=False).transpose(1,2).flatten(2)
            query_addition = self.semantic_output(coordinates)
        return super().forward(semantic, source_addresses, physical_content, native_words,
            query_addition=query_addition, **kwargs)
