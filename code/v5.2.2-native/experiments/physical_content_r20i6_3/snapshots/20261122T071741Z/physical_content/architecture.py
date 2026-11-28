"""IT6.3: full-source semantics and local/time-conditioned native execution."""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from physgen_native.context_alignment import native_text_context
from physgen_native.generator import sinusoidal_embedding_1d
from .content import SourceMemory
from .grounded_physics import PhysicalExecution
from .adaptation import LatentDetailHead


class PhysicalVideoModel(nn.Module):
    def __init__(self, wan, interface, *, qwen_width=4096, q_heads=32,
                 queries=256, rounds=2, sites=(0, 7, 14, 21, 28),
                 routing_sites=(0, 7), execution_sites=(14, 21, 28), global_sites=(14, 21),
                 window=5, query_batch=128, detail_alpha_init=.1, detail_hidden=128,
                 checkpointing=True):
        super().__init__()
        self.wan = wan.requires_grad_(False).eval()
        self.checkpointing = checkpointing
        self.injection_layers = tuple(sites)
        self.routing_layers = tuple(routing_sites)
        self.execution_layers = tuple(execution_sites)
        if len(set(sites)) != len(sites) or any(s < 0 or s >= len(wan.blocks) for s in sites):
            raise ValueError('Physical source depths must be valid and distinct')
        if set(routing_sites)&set(execution_sites) or set(routing_sites)|set(execution_sites)!=set(sites):
            raise ValueError('Route and FFN execution sites must partition physical sites')
        if not set(global_sites).issubset(execution_sites):
            raise ValueError('Global context must feed physical execution')
        self.register_buffer('condition_mean', interface['mean'].float())
        self.register_buffer('condition_scale', interface['scale'].float())
        self.enhancement = SourceMemory(qwen_width, wan.dim, q_heads, queries, rounds)
        self.physical_blocks = nn.ModuleList([
            PhysicalExecution(wan.blocks[depth], routing=depth in routing_sites,
                execution=depth in execution_sites, global_context=depth in global_sites,
                window=window, query_batch=query_batch) for depth in sites])
        self.detail_head=LatentDetailHead(wan.out_dim,detail_hidden,detail_alpha_init)

    def prepare_memory(self, evidence):
        words = (evidence['words'].detach().float()-self.condition_mean)/self.condition_scale
        request = (evidence['request_words'].detach().float()-self.condition_mean)/self.condition_scale
        native = evidence['native_condition'].detach().float()
        return self.enhancement(words, request, native)

    def prepare_content(self, evidence, text, *, caption_present=None, physical_present=None, video_times=None):
        text = text[None] if text.ndim == 2 else text
        if text.shape[1] > self.wan.text_len:
            raise ValueError('Native text exceeds its configured context length')
        with torch.no_grad():
            context = native_text_context(self.wan,
                text.to(next(self.wan.text_embedding.parameters()).dtype))
            request_length=text.shape[1]
        present = any(str(s).strip() for s in evidence.get('relations', ['present']))
        if physical_present is not None:present=bool(physical_present)
        memory = self.prepare_memory(evidence) if present else None
        if caption_present is None:
            caption_present = bool(str(evidence.get('caption', 'present')).strip())
        return dict(memory=memory, context=context,
                    text_length=request_length,
                    physical_present=present, caption_present=caption_present, video_times=video_times)

    def forward(self, noisy, sigma, content, *, mode='normal'):
        if noisy.shape[0] != 1:
            raise ValueError('Use one whole video and gradient accumulation')
        wan = self.wan
        wan.freqs = wan.freqs.to(noisy.device)
        x = wan.patch_embedding(noisy)
        geometry = tuple(x.shape[2:])
        x = x.flatten(2).transpose(1, 2)
        position = sigma.expand(x.shape[1])*1000
        with torch.autocast(noisy.device.type, enabled=False):
            embedding = wan.time_embedding(sinusoidal_embedding_1d(wan.freq_dim, position).float()[None])
            modulation = wan.time_projection(embedding).unflatten(-1, (6, wan.dim))
        grid = torch.tensor([geometry], dtype=torch.long)
        lengths = torch.tensor([x.shape[1]], dtype=torch.long)
        physical = dict(zip(self.injection_layers, self.physical_blocks))
        writes = {}
        context = content['context']
        for depth, native in enumerate(wan.blocks):
            if depth in physical:
                args = (native, x, modulation, lengths, grid, wan.freqs,
                        context, content['memory'])
                kwargs = dict(source_present=content['physical_present'],
                              caption_present=content['caption_present'],
                              video_times=content['video_times'],
                              diffusion_sigma=sigma,
                              text_length=content['text_length'], mode=mode)
                x, ratio = (checkpoint(physical[depth], *args, **kwargs, use_reentrant=False)
                    if self.checkpointing and torch.is_grad_enabled()
                    else physical[depth](*args, **kwargs))
                writes[str(depth)] = ratio
            else:
                args = (x, modulation, lengths, grid, wan.freqs, context, None)
                x = (checkpoint(native, *args, use_reentrant=False)
                     if self.checkpointing and torch.is_grad_enabled() else native(*args))
        prediction = wan.unpatchify(wan.head(x, embedding), grid)[0][None].float()
        native_velocity=prediction
        if mode!='detail_off':
            # Packed native head has patch_volume*C channels (192 in 5B).
            # Spatial refinement consumes C=48 only after native unpatchify.
            prediction=self.detail_head(prediction,sigma,schedule_off=mode=='schedule_off').float()
        detail_ratio=(prediction-native_velocity).detach().square().mean().sqrt()/native_velocity.detach().square().mean().sqrt().clamp_min(1e-8)
        return prediction, dict(physical_operand_relative=writes,detail_relative=detail_ratio)
