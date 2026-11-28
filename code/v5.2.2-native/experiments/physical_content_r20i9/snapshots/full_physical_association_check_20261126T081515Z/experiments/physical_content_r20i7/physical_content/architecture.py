"""Five same-structure source FFN responses in an otherwise native Wan forward.

Full source memory and video inputs are explicit checkpoint arguments. No
mutable forward context is relied on during backward recomputation.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .content import SourceMemory
from .source_response import SourceFFNResponse, token_noise_levels


class PhysicalVideoModel(nn.Module):
    def __init__(self, wan, interface, *, qwen_width=4096, q_heads=32,
                 sites=(0,7,14,21,28), checkpointing=True):
        super().__init__()
        self.wan = wan.requires_grad_(False)
        self.injection_layers = tuple(sites)
        if len(set(sites)) != len(sites) or any(i < 0 or i >= len(wan.blocks) for i in sites):
            raise ValueError('Use distinct actual Wan depth indices')
        self.enhancement = SourceMemory(qwen_width, wan.dim, q_heads, interface, sites=len(sites))
        self.physical_blocks = nn.ModuleList([SourceFFNResponse(wan.blocks[d], qwen_width) for d in sites])
        self.checkpointing = checkpointing

    def prepare_content(self, evidence, text, *, video_times, qwen_value=True):
        text = text[0] if text.ndim == 3 else text
        if text.ndim != 2 or not 0 < text.shape[0] <= self.wan.text_len:
            raise ValueError('Provide the untruncated native caption context')
        with torch.no_grad():
            padded = torch.cat((text, text.new_zeros(self.wan.text_len-text.shape[0], text.shape[1])))
            context = self.wan.text_embedding(padded[None])
        memory = self.enhancement(evidence,qwen_value=qwen_value)
        if memory is not None and len(memory[1]) != len(self.physical_blocks):
            raise ValueError('Each injection depth must have its own execution values')
        return dict(context=context, memory=memory, video_times=video_times,
                    source_target=self.enhancement.source_target(evidence) if memory is not None else None)

    @staticmethod
    def execute_site(native, physical, state, modulation, lengths, grid, freqs,
                     context, memory, video_times, source_target=None, source_support=None):
        shift, scale, gate, fs, fc, fg = (native.modulation.unsqueeze(0)+modulation.float()).unbind(2)
        features = native.norm1(state).float()*(1+scale)+shift
        state = state.float()+native.self_attn(features, lengths, grid, freqs).float()*gate
        semantic = state+native.cross_attn(native.norm3(state), context, None)
        ffn_input = native.norm2(semantic).float()*(1+fc)+fs
        preactivation = native.ffn[0](ffn_input)
        output = semantic+native.ffn[2](native.ffn[1](preactivation)).float()*fg
        delta = physical(semantic, ffn_input, memory, native.ffn, fg,
                         tuple(map(int,grid[0])), video_times, preactivation,
                         source_target, source_support)
        if source_target is not None:
            delta, source_loss = delta
            return output+delta, source_loss
        return output+delta

    def forward(self, noisy, frame_sigma, content, *, mode='normal', source_cycle=False, valid=None):
        from wan.modules.model import sinusoidal_embedding_1d
        if noisy.shape[0] != 1 or mode not in ('normal','off'):
            raise ValueError('One full video per microbatch, with an explicit physical mode')
        wan = self.wan
        wan.freqs = wan.freqs.to(noisy.device)
        state = wan.patch_embedding(noisy)
        geometry = tuple(state.shape[2:])
        if content['video_times'].shape != (1, geometry[0]):
            raise ValueError('Physical time and latent time axes disagree')
        if frame_sigma.numel() == 1:
            frame_sigma = frame_sigma.reshape(()).expand(geometry[0])
        if tuple(frame_sigma.shape) != (geometry[0],):
            raise ValueError('One diffusion coordinate per latent time position')
        state = state.flatten(2).transpose(1,2)
        position = token_noise_levels(frame_sigma, *geometry[1:])*1000
        with torch.autocast(noisy.device.type, enabled=False):
            embedding = wan.time_embedding(sinusoidal_embedding_1d(wan.freq_dim, position).float()[None])
            modulation = wan.time_projection(embedding).unflatten(-1,(6,wan.dim))
        grid = torch.tensor([geometry], dtype=torch.long)
        lengths = torch.tensor([math.prod(geometry)], dtype=torch.long)
        sites = {depth:(index,physical) for index,(depth,physical) in
                 enumerate(zip(self.injection_layers,self.physical_blocks))}
        source_losses = []
        support = None
        if source_cycle:
            if valid is None or valid.shape != noisy.shape[-2:]:
                raise ValueError('Source recovery requires the generation objective valid canvas')
            support = F.avg_pool2d(valid.float()[None,None], kernel_size=wan.patch_size[1:],
                                   stride=wan.patch_size[1:]).flatten(1).repeat(1, geometry[0])
        for depth, native in enumerate(wan.blocks):
            if depth in sites and content['memory'] is not None and mode != 'off':
                site,physical = sites[depth]
                keys,values = content['memory']
                args = (native,physical,state,modulation,lengths,grid,wan.freqs,
                        content['context'],(keys,values[site]),content['video_times'],
                        content['source_target'] if source_cycle else None, support)
                result = (checkpoint(self.execute_site,*args,use_reentrant=False)
                          if self.checkpointing and torch.is_grad_enabled()
                          else self.execute_site(*args))
                if source_cycle:
                    state, source_loss = result
                    source_losses.append(source_loss)
                else:
                    state = result
            else:
                args = (state,modulation,lengths,grid,wan.freqs,content['context'],None)
                state = (checkpoint(native,*args,use_reentrant=False)
                         if self.checkpointing and torch.is_grad_enabled() else native(*args))
        prediction = wan.unpatchify(wan.head(state,embedding),grid)[0][None].float()
        if source_cycle:
            source_loss = torch.stack(source_losses).mean() if source_losses else prediction.new_zeros(())
            return prediction, source_loss
        return prediction
