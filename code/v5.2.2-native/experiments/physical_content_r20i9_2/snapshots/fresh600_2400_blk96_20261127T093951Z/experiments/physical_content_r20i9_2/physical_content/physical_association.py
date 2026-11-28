"""IT9.2: physical conditions change the next native query and video values.

One real native attention consumes both responses. The private value matrix
starts from that actual destination Wan layer, without a separate output gain.
Both responses use the NEXT block's actual video state and the current R read.
"""
import copy

import torch
from torch import nn

from .physics_reading import trainable_weight_copy


class PhysicalAssociationModule(nn.Module):
    def __init__(self, destination_block):
        super().__init__()
        if not isinstance(destination_block.self_attn.q, nn.Linear):
            raise TypeError('Copy the actual destination query before native LoRA installation')
        self.norm = copy.deepcopy(destination_block.norm1).float().requires_grad_(False)
        self.query = trainable_weight_copy(destination_block.self_attn.q)
        self.value = trainable_weight_copy(destination_block.self_attn.v)

    def condition_operand(self, state, read, scale):
        if state.shape != read.shape:
            raise ValueError('Associate the same actual full-video token positions')
        with torch.autocast(state.device.type, enabled=False):
            operand = (self.norm(state.float()+read.float())-self.norm(state.float()))
            return operand*(1+scale.float())

    def query_increment(self, state, read, scale):
        return self.query(self.condition_operand(state, read, scale))

    def forward(self, native, state, modulation, lengths, grid, freqs, context,
                read, mode='normal'):
        from wan.modules.model import flash_attention, rope_apply
        shift, scale, gate, fs, fc, fg = (native.modulation.unsqueeze(0)
                                         +modulation.float()).unbind(2)
        features = native.norm1(state).float()*(1+scale)+shift
        attention = native.self_attn
        raw_q = attention.q(features)
        operand = self.condition_operand(state, read, scale)
        delta = self.query(operand)
        # Keep the original BF16-normalization result as the reference. A
        # source increment is normalized in FP32 before adding its effect;
        # casting raw_q+delta to BF16 first can erase the entire small update.
        # Both FP32 terms use the SAME CURRENT native q norm, with gradients.
        q_native = attention.norm_q(raw_q)
        with torch.autocast(state.device.type, enabled=False):
            q = q_native.float() + (attention.norm_q(raw_q.float()+delta)
                                   - attention.norm_q(raw_q.float()))
        batch, count, _ = state.shape
        shape = (batch, count, attention.num_heads, attention.head_dim)
        q = q.reshape(shape)
        k = attention.norm_k(attention.k(features)).reshape(shape)
        native_value = attention.v(features)
        with torch.autocast(state.device.type, enabled=False):
            value_change = (torch.zeros_like(native_value, dtype=torch.float32)
                            if mode == 'physical_value_off'
                            else self.value(operand))
            v = (native_value.float() + value_change).reshape(shape)
        attended = flash_attention(q=rope_apply(q,grid,freqs),
            k=rope_apply(k,grid,freqs),v=v,k_lens=lengths,window_size=attention.window_size)
        state = state.float()+attention.o(attended.flatten(2)).float()*gate
        semantic = state+native.cross_attn(native.norm3(state),context,None)
        return semantic+native.ffn(native.norm2(semantic).float()*(1+fc)+fs).float()*fg
