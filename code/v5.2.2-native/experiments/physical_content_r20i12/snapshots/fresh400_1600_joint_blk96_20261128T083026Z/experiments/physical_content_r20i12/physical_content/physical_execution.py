"""Unsubmitted execution prototype prompted by the actual IT11 step100 failure.

Reasoning is read independently. Its change must pass through the pretrained
visual FFN in a scene-grounded state before it can enter the native hidden
stream. No raw reasoning read is independently added to that stream.
The candidate still requires actual full-size and generated-video validation.
"""
import torch

from experiments.physical_content_r20i11.physical_content.physical_block import (
    CooperativePhysicalBlock, linear_delta)


class PhysicalExecution(CooperativePhysicalBlock):
    modes = ('normal', 'source_mean_values', 'physical_video_context_off',
             'caption_grounding_off')

    def forward(self, state, modulation, lengths, grid, freqs, words, native_words,
                *, native, context, time_encoding=None, mode='normal'):
        if mode not in self.modes:
            raise ValueError('Use a declared physical execution control')
        block = self.block
        shift, scale, gate, fs, fc, fg = (
            block.modulation.unsqueeze(0) + modulation.float()).unbind(2)
        if mode == 'physical_video_context_off':
            observed = state.float()
        else:
            operand = block.norm1(state).float() * (1 + scale) + shift
            observed = state.float() + block.self_attn(
                operand, lengths, grid, freqs).float() * gate
        read = self.read_change(observed, words, native_words,
            time_encoding=time_encoding, mean_values=mode == 'source_mean_values')
        # The copied FFN was pretrained AFTER caption attention. Preserve
        # that visual input, with the same frozen caption path as the backbone.
        # Caption never joins the reasoning K/V memory or its softmax.
        scene = observed if mode == 'caption_grounding_off' else observed + (
            native.cross_attn(native.norm3(observed), context, None).float())
        with torch.autocast(state.device.type, enabled=False):
            baseline = block.norm2(scene.float())
            normalization_change = block.norm2(scene.float() + read) - baseline
            operand = baseline * (1 + fc) + fs
            operand_change = normalization_change * (1 + fc)
            up, activation, down = block.ffn
            # The complete differential visual execution uses the same FP32
            # arithmetic in both terms, as in the evaluated MQ physical FFN.
            # Native generation retains its original mixed-precision path.
            features = up(operand)
            feature_change = linear_delta(operand_change, up)
            change = activation(features.float() + feature_change) - activation(features.float())
            # No parallel read-to-H shortcut. The actual visual execution
            # remains full-width, fully trainable, and uses native time gating.
            return linear_delta(change, down) * fg

    def forward_native(self, native, state, modulation, lengths, grid, freqs,
                       context, words, native_words, time_encoding=None, mode='normal'):
        change = self(state, modulation, lengths, grid, freqs, words, native_words,
            native=native, context=context, time_encoding=time_encoding, mode=mode)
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
