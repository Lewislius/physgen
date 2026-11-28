"""Whole-video IT6 execution using official depth-matched physical copies."""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from physgen_native.context_alignment import native_text_context
from physgen_native.generator import sinusoidal_embedding_1d
from .content import SourceMemory
from .grounded_physics import GroundedPhysicalBlock, native_block_with_semantic_state


class PhysicalVideoModel(nn.Module):
    def __init__(self, wan, interface, *, qwen_width=4096, q_heads=32,
                 queries=256, rounds=2, sites=(0, 7, 14, 21, 28), checkpointing=True, local_spatial_dilation=2):
        super().__init__()
        self.wan = wan.requires_grad_(False).eval()
        self.checkpointing = checkpointing
        self.injection_layers = tuple(sites)
        if len(set(sites)) != len(sites) or any(s < 0 or s >= len(wan.blocks) for s in sites):
            raise ValueError('Physical source depths must be valid and distinct')
        self.register_buffer('condition_mean', interface['mean'].float())
        self.register_buffer('condition_scale', interface['scale'].float())
        self.enhancement = SourceMemory(qwen_width, wan.dim, q_heads, queries, rounds)
        self.physical_blocks = nn.ModuleList([
            GroundedPhysicalBlock(wan.blocks[depth], spatial_dilation=local_spatial_dilation) for depth in sites])

    def prepare_memory(self, evidence):
        words = (evidence['words'].detach().float()-self.condition_mean)/self.condition_scale
        request = (evidence['request_words'].detach().float()-self.condition_mean)/self.condition_scale
        native = evidence['native_condition'].detach().float()
        if native.ndim != 2 or native.shape != (words.shape[0], self.wan.dim):
            raise ValueError('Physical memory must use aligned Wan2.1 native words')
        return self.enhancement(words, request, native)

    def prepare_content(self, evidence, text, negative_evidence=None):
        text = text[None] if text.ndim == 2 else text
        if text.shape[1] > self.wan.text_len:
            raise ValueError('Native text exceeds its configured context length')
        with torch.no_grad():
            context = native_text_context(self.wan,
                text.to(next(self.wan.text_embedding.parameters()).dtype))
        present = any(str(s).strip() for s in evidence.get('relations', ['present']))
        memory = self.prepare_memory(evidence)
        negative = None
        if present and negative_evidence is not None:
            # Match the inference reasoning-swap intervention: keep the current
            # explicit request in both arms and replace only reasoning content.
            # Otherwise the loss can distinguish requests instead of learning
            # whether the reasoning fits the same requested video.
            negative_evidence = dict(negative_evidence)
            for key in ('request_words', 'request_word_strings'):
                if key in evidence:
                    negative_evidence[key] = evidence[key]
            with torch.no_grad():
                negative = self.prepare_memory(negative_evidence)
        return dict(memory=memory, negative_memory=negative, context=context,
                    physical_present=present)

    def forward(self, noisy, sigma, content, *, mode='normal'):
        if noisy.shape[0] != 1:
            raise ValueError('Use one whole video and gradient accumulation')
        wan = self.wan
        if noisy.ndim != 5 or noisy.shape[1] != wan.in_dim:
            raise ValueError('Latent channels must match the official Wan2.1 VAE')
        wan.freqs = wan.freqs.to(noisy.device)
        x = wan.patch_embedding(noisy)
        geometry = tuple(x.shape[2:])
        x = x.flatten(2).transpose(1, 2)
        position = sigma.reshape(1).float()*1000
        with torch.autocast(noisy.device.type, enabled=False):
            embedding = wan.time_embedding(sinusoidal_embedding_1d(wan.freq_dim, position).float())
            modulation = wan.time_projection(embedding).unflatten(1, (6, wan.dim))
        grid = torch.tensor([geometry], dtype=torch.long)
        lengths = torch.tensor([x.shape[1]], dtype=torch.long)
        physical = dict(zip(self.injection_layers, self.physical_blocks))
        losses, writes = [], {}
        context = content['context']
        for depth, native in enumerate(wan.blocks):
            before = x
            if depth in physical:
                args = (native, x, modulation, lengths, grid, wan.freqs, context)
                x, semantic = (checkpoint(native_block_with_semantic_state, *args, use_reentrant=False)
                    if self.checkpointing and torch.is_grad_enabled()
                    else native_block_with_semantic_state(*args))
                args = (before, semantic, modulation, lengths, grid, wan.freqs,
                        context, content['memory'])
                kwargs = dict(source_present=content['physical_present'],
                              negative_memory=content.get('negative_memory'), mode=mode)
                delta, matching = (checkpoint(physical[depth], *args, **kwargs, use_reentrant=False)
                    if self.checkpointing and torch.is_grad_enabled()
                    else physical[depth](*args, **kwargs))
                writes[str(depth)] = (delta.detach().square().mean().sqrt()
                    /x.detach().square().mean().sqrt().clamp_min(1e-8))
                x = x+delta
                losses.append(matching)
            else:
                args = (x, modulation, lengths, grid, wan.freqs, context, None)
                x = (checkpoint(native, *args, use_reentrant=False)
                     if self.checkpointing and torch.is_grad_enabled() else native(*args))
        prediction = wan.unpatchify(wan.head(x, embedding), grid)[0][None].float()
        return prediction, dict(read_matching=torch.stack(losses).mean(), writes=writes)
