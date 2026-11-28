"""IT6.4: unchanged native block computation, one TAR read, explicit local execution."""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from physgen_native.context_alignment import native_text_context
from physgen_native.generator import sinusoidal_embedding_1d
from .content import SourceMemory
from .grounded_physics import PhysicalExecution, native_block_states, EXECUTION_MODES


class PhysicalVideoModel(nn.Module):
    def __init__(self, wan, interface, *, qwen_width=4096, q_heads=32, rounds=2,
                 sites=(0, 7, 14, 21, 28), execution_sites=(14, 21, 28),
                 local_query_chunk=64, local_checkpointing=True, checkpointing=True):
        super().__init__()
        self.wan = wan.requires_grad_(False).eval()
        self.checkpointing = checkpointing
        self.injection_layers, self.execution_layers = tuple(sites), tuple(execution_sites)
        if (len(set(sites)) != len(sites) or any(i < 0 or i >= len(wan.blocks) for i in sites)
                or not set(execution_sites) <= set(sites)):
            raise ValueError('Physical sites must have distinct valid native depths')
        self.register_buffer('condition_mean', interface['mean'].float())
        self.register_buffer('condition_scale', interface['scale'].float())
        if not bool(torch.isfinite(self.condition_scale).all()) or bool((self.condition_scale <= 0).any()):
            raise ValueError('Invalid cached input normalization')
        self.enhancement = SourceMemory(qwen_width, wan.dim, q_heads, rounds)
        self.physical_blocks = nn.ModuleList([PhysicalExecution(wan.blocks[depth],
            local_execution=depth in execution_sites, query_chunk=local_query_chunk,
            checkpointing=local_checkpointing) for depth in sites])
        # Copies inherit requires_grad=False from the frozen backbone. Activate
        # the independent copies explicitly; never unfreeze the source blocks.
        self.physical_blocks.requires_grad_(True)

    def prepare_memory(self, evidence):
        words = (evidence['words'].detach().float()-self.condition_mean)/self.condition_scale
        request = (evidence['request_words'].detach().float()-self.condition_mean)/self.condition_scale
        return self.enhancement(words, request, evidence['native_condition'].detach().float())

    def prepare_content(self, evidence, text, *, video_times):
        text = text[None] if text.ndim == 2 else text
        if text.shape[1] > self.wan.text_len:
            raise ValueError('Native caption exceeds its configured context length')
        with torch.no_grad():
            context = native_text_context(self.wan, text.to(next(self.wan.text_embedding.parameters()).dtype))
        present = any(str(s).strip() for s in evidence.get('relations', ['present']))
        return dict(memory=self.prepare_memory(evidence) if present else None,
                    context=context, physical_present=present, video_times=video_times)

    def forward(self, noisy, sigma, content, *, mode='normal'):
        if noisy.shape[0] != 1 or mode not in EXECUTION_MODES:
            raise ValueError('One whole video and a supported execution mode required')
        wan = self.wan
        wan.freqs = wan.freqs.to(noisy.device)
        x = wan.patch_embedding(noisy)
        geometry = tuple(x.shape[2:])
        times = content['video_times']
        if times is None or tuple(times.shape) != (1, geometry[0]):
            raise ValueError('Training and sampling must provide identical latent-time geometry')
        x = x.flatten(2).transpose(1, 2)
        position = sigma.expand(x.shape[1])*1000
        with torch.autocast(noisy.device.type, enabled=False):
            embedding = wan.time_embedding(sinusoidal_embedding_1d(wan.freq_dim, position).float()[None])
            modulation = wan.time_projection(embedding).unflatten(-1, (6, wan.dim))
        grid = torch.tensor([geometry], dtype=torch.long)
        lengths = torch.tensor([x.shape[1]], dtype=torch.long)
        physical = dict(zip(self.injection_layers, self.physical_blocks))
        writes = {}
        for depth, native in enumerate(wan.blocks):
            if depth in physical and content['physical_present'] and mode != 'off':
                args = (native, x, modulation, lengths, grid, wan.freqs, content['context'])
                values = (checkpoint(native_block_states, *args, use_reentrant=False)
                          if self.checkpointing and torch.is_grad_enabled() else native_block_states(*args))
                x, semantic, features = values
                args = (x, semantic, features, grid, wan.freqs, content['memory'], times)
                delta, norms = (checkpoint(physical[depth], *args, mode=mode, use_reentrant=False)
                    if self.checkpointing and torch.is_grad_enabled() else physical[depth](*args, mode=mode))
                denom = x.detach().square().mean().sqrt().clamp_min(1e-8)
                writes[str(depth)] = dict(reasoning_relative_rms=norms[0]/denom,
                    local_relative_rms=norms[1]/denom,
                    total_relative_rms=delta.detach().square().mean().sqrt()/denom)
                x = x+delta
            else:
                args = (x, modulation, lengths, grid, wan.freqs, content['context'], None)
                x = (checkpoint(native, *args, use_reentrant=False)
                     if self.checkpointing and torch.is_grad_enabled() else native(*args))
        prediction = wan.unpatchify(wan.head(x, embedding), grid)[0][None].float()
        return prediction, dict(writes=writes)
