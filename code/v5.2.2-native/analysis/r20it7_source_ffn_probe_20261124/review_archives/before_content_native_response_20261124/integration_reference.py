"""CPU integration reference. No checkpoint loader, trainer, sampler or launcher.

The model still runs the native patch/time/text embeddings and output head.
Only the selected block forwards add the candidate's source FFN response.
"""
import math

from torch import nn

from reference import SourceKV, SourceFFNResponse, token_noise_levels


class SourceBlock(nn.Module):
    def __init__(self, native, depth, execution_log):
        super().__init__()
        self.native = native
        self.depth = depth
        self.physical = SourceFFNResponse(native)
        self.execution_log = execution_log
        self.memory = None

    def forward(self, x, e, seq_lens, grid_sizes, freqs, context, context_lens):
        native = self.native
        if self.memory is None:
            return native(x, e, seq_lens, grid_sizes, freqs, context, context_lens)
        self.execution_log.append(self.depth)
        modulation = (native.modulation.unsqueeze(0) + e).chunk(6, dim=2)
        shift, scale, attention_gate, ffn_shift, ffn_scale, ffn_gate = (
            item.squeeze(2) for item in modulation)
        features = native.norm1(x).float() * (1 + scale) + shift
        x = x + native.self_attn(features, seq_lens, grid_sizes, freqs) * attention_gate
        semantic = x + native.cross_attn(native.norm3(x), context, context_lens)
        ffn_input = native.norm2(semantic).float() * (1 + ffn_scale) + ffn_shift
        result = semantic + native.ffn(ffn_input) * ffn_gate
        # Feed the actual same-layer PRE-FFN input, not the completed block output.
        delta = self.physical(semantic, ffn_input, self.memory, native.ffn,
                              ffn_gate, tuple(map(int, grid_sizes[0])))
        return result + delta


class BackboneReference(nn.Module):
    def __init__(self, wan, qwen_width, sites=(0, 7, 14, 21, 28)):
        super().__init__()
        self.wan = wan.requires_grad_(False)
        self.source_memory = SourceKV(qwen_width, wan.dim)
        self.sites = tuple(sites)
        self.executed_sites = []
        if len(set(sites)) != len(sites) or any(i < 0 or i >= len(wan.blocks) for i in sites):
            raise ValueError('Sites must be distinct actual Wan layer indices')
        for depth in sites:
            wan.blocks[depth] = SourceBlock(wan.blocks[depth], depth, self.executed_sites)

    def forward(self, noisy, frame_sigma, caption, enhanced_words, native_words,
                source_present=True):
        if noisy.shape[0] != 1 or self.wan.patch_size[0] != 1:
            raise ValueError('This reference covers the single-video Wan 5B temporal interface')
        geometry = tuple(s // p for s,p in zip(noisy.shape[2:], self.wan.patch_size))
        if frame_sigma.shape != (geometry[0],):
            raise ValueError('One local noise coordinate is required per latent time')
        memory = self.source_memory(enhanced_words, native_words) if source_present else None
        self.executed_sites.clear()
        for depth in self.sites:
            self.wan.blocks[depth].memory = memory
        time = token_noise_levels(frame_sigma, *geometry[1:])[None] * 1000
        try:
            return self.wan([noisy[0]], time, [caption], math.prod(geometry))[0][None]
        finally:
            # Inner response checkpoints receive tensors explicitly and do not
            # depend on this mutable forward-only context during backward.
            for depth in self.sites:
                self.wan.blocks[depth].memory = None
