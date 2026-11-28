"""Depth-matched physical processing BEFORE the corresponding native block.

This is an unsubmitted IT11 prototype, not the frozen IT10 implementation.
The private block coordinates video attention, complete-reasoning reading and
FFN processing. Its source-dependent change enters the actual native layer.
"""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F


def linear_delta(value, projection):
    """Apply the shared weight to a change without duplicating an affine bias."""
    with torch.autocast(value.device.type, enabled=False):
        return F.linear(value.float(), projection.weight.float())


def projection_change(value, learned, reference, *, use_bias=False):
    """Apply the FP32 weight change instead of subtracting two large outputs."""
    with torch.autocast(value.device.type, enabled=False):
        bias = None
        if use_bias and learned.bias is not None:
            bias = learned.bias.float() - reference.bias.float()
        return F.linear(value.float(), learned.weight.float() - reference.weight.float(), bias)


class CooperativePhysicalBlock(nn.Module):
    modes = ('normal', 'source_mean_values', 'physical_ffn_off',
             'physical_video_context_off')

    def __init__(self, native_block, source_width):
        super().__init__()
        # Callers must pass the corresponding original depth BEFORE adding LoRA.
        self.block = copy.deepcopy(native_block).float().requires_grad_(True)
        self.native_reasoning_reference = nn.ModuleDict({
            name: copy.deepcopy(getattr(native_block.cross_attn, name))
            for name in ('k', 'v', 'o', 'norm_k')}).float().requires_grad_(False)
        self.address = nn.Linear(source_width, native_block.dim, bias=False)
        self.content = nn.Linear(source_width, native_block.dim, bias=False)
        nn.init.zeros_(self.address.weight)
        nn.init.zeros_(self.content.weight)
        # These affine biases cancel identically in the source-relative change.
        for projection in (self.block.cross_attn.v, self.block.cross_attn.o,
                           self.block.ffn[2]):
            if projection.bias is not None:
                projection.bias.requires_grad_(False)

    def read_change(self, state, words, native_words, *, time_encoding=None,
                    mean_values=False):
        if (words.ndim != 3 or native_words.ndim != 3
                or words.shape[:2] != native_words.shape[:2]
                or not words.shape[1] or words.shape[0] != state.shape[0]):
            raise ValueError('Read the complete aligned reasoning for this video')
        attention = self.block.cross_attn
        reference = self.native_reasoning_reference
        heads, dim = attention.num_heads, attention.dim // attention.num_heads
        split = lambda x: x.unflatten(-1, (heads, dim)).transpose(1, 2)
        with torch.autocast(state.device.type, enabled=False):
            query = attention.q(self.block.norm3(state.float()))
            if time_encoding is not None:
                if time_encoding.shape != query.shape:
                    raise ValueError('Physical time must match the actual video positions')
                query = query + time_encoding.float()
            query = split(attention.norm_q(query))
            original_key = reference['k'](native_words.float())
            enhanced_key = original_key + projection_change(native_words,
                attention.k, reference['k'], use_bias=True) + linear_delta(
                self.address(words.float()), attention.k)
            original_value = linear_delta(native_words, reference['v'])
            # The entire reasoning has a trainable native-language value path.
            # Its learned conversion is not canceled by a second use of the
            # same current V/O weights in the reference.
            value_change = projection_change(native_words, attention.v, reference['v']) + linear_delta(
                self.content(words.float()), attention.v)
            if mean_values:
                original_value = original_value.mean(1, keepdim=True).expand_as(original_value)
                value_change = value_change.mean(1, keepdim=True).expand_as(value_change)
            reference_weights = (query @ split(reference['norm_k'](original_key)).transpose(-1, -2)
                                 / math.sqrt(dim)).softmax(-1)
            enhanced_weights = (query @ split(attention.norm_k(enhanced_key)).transpose(-1, -2)
                                / math.sqrt(dim)).softmax(-1)
            # Trainable enhanced reading minus the frozen corresponding native
            # reasoning reader. Q is shared, so both reads use the same video
            # query. Changes remain FP32, including the K/V/O learning path.
            change = ((enhanced_weights - reference_weights) @ split(original_value)
                      + enhanced_weights @ split(value_change))
            original_read = (reference_weights @ split(original_value)).transpose(1, 2).flatten(2)
            output_change = projection_change(original_read, attention.o, reference['o'])
            return linear_delta(change.transpose(1, 2).flatten(2), attention.o) + output_change

    def forward(self, state, modulation, lengths, grid, freqs, words, native_words,
                *, time_encoding=None, mode='normal'):
        if mode not in self.modes:
            raise ValueError('Unknown IT11 physical component intervention: ' + mode)
        block = self.block
        shift, scale, gate, ff_shift, ff_scale, ff_gate = (
            block.modulation.unsqueeze(0) + modulation.float()).unbind(2)
        if mode == 'physical_video_context_off':
            observed = state.float()
        else:
            operand = block.norm1(state).float() * (1 + scale) + shift
            observed = state.float() + block.self_attn(
                operand, lengths, grid, freqs).float() * gate
        read = self.read_change(observed, words, native_words,
                               time_encoding=time_encoding,
                               mean_values=mode == 'source_mean_values')
        if mode == 'physical_ffn_off':
            return read
        # This block's FFN jointly processes the video state and its physical
        # change. The unchanged video output is never written a second time.
        with torch.autocast(state.device.type, enabled=False):
            normalized = block.norm2(observed.float())
            normalized_change = block.norm2(observed.float() + read) - normalized
            base_operand = normalized * (1 + ff_scale) + ff_shift
            operand_change = normalized_change * (1 + ff_scale)
        up, activation, down = block.ffn
        base_features = up(base_operand)
        feature_change = linear_delta(operand_change, up)
        with torch.autocast(state.device.type, enabled=False):
            activation_change = (activation(base_features.float() + feature_change)
                                 - activation(base_features.float()))
            return read + linear_delta(activation_change, down) * ff_gate

    def forward_native(self, native, state, modulation, lengths, grid, freqs,
                       context, words, native_words, time_encoding=None, mode='normal'):
        """The physical update precedes THIS layer's native attention.

        Retain the native normalization arithmetic at zero physical change,
        including when the first patch embedding is BF16. Simply promoting
        that input to FP32 before LayerNorm would change the native baseline.
        """
        change = self(state, modulation, lengths, grid, freqs, words, native_words,
                      time_encoding=time_encoding, mode=mode)
        shift, scale, gate, fs, fc, fg = (
            native.modulation.unsqueeze(0) + modulation.float()).unbind(2)
        normalized = native.norm1(state)
        with torch.autocast(state.device.type, enabled=False):
            normalization_change = (native.norm1(state.float() + change)
                                    - native.norm1(state.float()))
        operand = (normalized.float() + normalization_change) * (1 + scale) + shift
        attended = native.self_attn(operand, lengths, grid, freqs)
        updated = state.float() + change + attended.float() * gate
        semantic = updated + native.cross_attn(native.norm3(updated), context, None)
        return semantic + native.ffn(native.norm2(semantic).float() * (1 + fc) + fs).float() * fg
