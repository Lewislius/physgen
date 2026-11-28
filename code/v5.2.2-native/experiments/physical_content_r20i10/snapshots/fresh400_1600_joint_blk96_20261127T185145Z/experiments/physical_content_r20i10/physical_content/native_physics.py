"""Physical conditions participate in ONE native video block execution.

There is no pre-H write, second complete-video block, or output residual gain.
The ordinary video values and native FFN features carry the generated content.
Both attention interactions and FFN channel processing receive physical text.
"""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F


def linear_without_bias(value, module):
    with torch.autocast(value.device.type, enabled=False):
        if not isinstance(module, nn.Linear):
            raise TypeError('Physical sites own their full native projections')
        return F.linear(value.float(), module.weight.float())


class PhysicalReading(nn.Module):
    def __init__(self, native_block, source_width):
        super().__init__()
        native = native_block.cross_attn
        self.width, self.heads = native.dim, native.num_heads
        self.norm = copy.deepcopy(native_block.norm3).float().requires_grad_(True)
        for name in ('q', 'k', 'norm_q', 'norm_k'):
            setattr(self, name, copy.deepcopy(getattr(native, name)).float().requires_grad_(True))
        for name in ('v', 'o'):
            original = getattr(native, name)
            projection = nn.Linear(original.in_features, original.out_features, bias=False,
                                   device=original.weight.device, dtype=torch.float32)
            with torch.no_grad():
                projection.weight.copy_(original.weight)
            setattr(self, name, projection)
        self.address = nn.Linear(source_width, self.width, bias=False)
        self.content = nn.Linear(source_width, self.width, bias=False)
        # One neutral content interface: the first generation update reaches
        # the Qwen-to-execution projection, not a free scalar/channel gain.
        nn.init.zeros_(self.address.weight)
        nn.init.zeros_(self.content.weight)

    def forward(self, state, words, native_words, time_encoding=None, mean_values=False):
        if words.shape[:2] != native_words.shape[:2] or words.shape[1] == 0:
            raise ValueError('Every complete source word needs its own native carrier')
        heads, dim = self.heads, self.width // self.heads
        split = lambda x: x.unflatten(-1, (heads, dim)).transpose(1, 2)
        with torch.autocast(state.device.type, enabled=False):
            query = self.q(self.norm(state.float()))
            # Time selects applicable source content; it never scales outputs.
            if time_encoding is not None:
                query = query + time_encoding.float()
            key = self.k(native_words.float() + self.address(words.float()))
            weights = (split(self.norm_q(query)) @ split(self.norm_k(key)).transpose(-1, -2)
                       / math.sqrt(dim)).softmax(-1)
            values = self.v(native_words.float()) * self.content(words.float())
            if mean_values:
                values = values.mean(1, keepdim=True).expand_as(values)
            return self.o((weights @ split(values)).transpose(1, 2).flatten(2))


def conditional_norm(original, delta, norm):
    # Preserve the original BF16 normalization arithmetic at exact neutrality,
    # while computing the physical change without early BF16 cancellation.
    baseline = norm(original)
    with torch.autocast(original.device.type, enabled=False):
        response = norm(original.float() + delta.float()) - norm(original.float())
    return baseline.float() + response


class JointPhysicalSite(nn.Module):
    def __init__(self, native_block, source_width):
        super().__init__()
        self.reader = PhysicalReading(native_block, source_width)

    def forward(self, native, state, modulation, lengths, grid, freqs, context,
                words, native_words, time_encoding=None, mode='normal'):
        if mode not in ('normal', 'source_mean_values', 'physical_attention_off',
                        'physical_features_off', 'off'):
            raise ValueError(mode)
        from wan.modules.model import flash_attention, rope_apply
        shift, scale, gate, fs, fc, fg = (
            native.modulation.unsqueeze(0) + modulation.float()).unbind(2)
        # Read before this same layer's attention, from the real layer input.
        read = self.reader(state, words, native_words, time_encoding,
                           mean_values=mode == 'source_mean_values')
        if mode == 'off':
            read = read * 0
        features = native.norm1(state).float() * (1 + scale) + shift
        attention = native.self_attn
        query, key, value = attention.q(features), attention.k(features), attention.v(features)
        if mode not in ('off', 'physical_attention_off'):
            query = conditional_norm(query, linear_without_bias(read, attention.q), attention.norm_q)
            key = conditional_norm(key, linear_without_bias(read, attention.k), attention.norm_k)
        else:
            query, key = attention.norm_q(query), attention.norm_k(key)
        b, n, _ = state.shape
        shape = (b, n, attention.num_heads, attention.head_dim)
        attended = flash_attention(q=rope_apply(query.reshape(shape), grid, freqs),
            k=rope_apply(key.reshape(shape), grid, freqs), v=value.reshape(shape),
            k_lens=lengths, window_size=attention.window_size)
        state = state.float() + attention.o(attended.flatten(2)).float() * gate
        semantic = state + native.cross_attn(native.norm3(state), context, None)
        operand = native.norm2(semantic).float() * (1 + fc) + fs
        up, activation, down = native.ffn
        visual_features = activation(up(operand))
        result = down(visual_features).float()
        if mode not in ('off', 'physical_features_off'):
            gain = linear_without_bias(read, up)
            # Same native features, same native down projection. Algebraically
            # down(features * (1 + gain)); splitting its linear contribution
            # keeps small physical effects in FP32 and adds no second bias.
            result = result + linear_without_bias(visual_features.float() * gain, down)
        return semantic + result * fg
