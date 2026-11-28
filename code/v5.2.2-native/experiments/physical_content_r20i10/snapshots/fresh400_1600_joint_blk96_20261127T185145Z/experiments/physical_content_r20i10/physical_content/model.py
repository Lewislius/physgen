"""Complete-source conditioning inside the actual whole-video Wan blocks."""
import copy
import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .native_physics import JointPhysicalSite
from .source import CompleteReasoningEnhancement, ReasoningTokens
from experiments.physical_content_r20i9_2.physical_content.lora import FrozenBaseLoRALinear
from experiments.physical_content_r20i9_2.physical_content.video_time import video_time_encoding


class JointPhysicalWan(nn.Module):
    schema = 'R20IT10-native-joint-physical-generation-v1'
    modes = ('normal', 'off', 'reasoning_swapped', 'source_mean_values',
             'physical_attention_off', 'physical_features_off')

    def __init__(self, wan, text_model, *, chat_template, rank=32,
                 sites=(0, 7, 14, 21, 28), checkpointing=True):
        super().__init__()
        self.wan = wan.eval().requires_grad_(False)
        self.sites = tuple(sites)
        if (not self.sites or len(set(self.sites)) != len(self.sites)
                or any(d < 0 or d >= len(wan.blocks) for d in self.sites)
                or wan.patch_size[0] != 1):
            raise ValueError('Use independent actual depths and the native video-time patch')
        self.extractor = CompleteReasoningEnhancement(text_model, chat_template)
        # Copy each reader before adapting its corresponding original layer.
        self.physical_sites = nn.ModuleList([
            JointPhysicalSite(wan.blocks[d], self.extractor.width) for d in self.sites])
        self.native_rank = int(rank)
        self.checkpointing = bool(checkpointing)
        for depth, block in enumerate(wan.blocks):
            if depth in self.sites:
                block.self_attn.float().requires_grad_(True)
                block.ffn.float().requires_grad_(True)
            else:
                for name in ('q', 'k', 'v', 'o'):
                    setattr(block.self_attn, name,
                            FrozenBaseLoRALinear(getattr(block.self_attn, name), rank, rank))
                for index in (0, 2):
                    block.ffn[index] = FrozenBaseLoRALinear(block.ffn[index], rank, rank)
        self.learned_names = tuple(n for n, p in self.named_parameters() if p.requires_grad)
        if any(n.startswith('extractor.foundation.') for n in self.learned_names):
            raise ValueError('Original Qwen weights must remain frozen')
        if any(p.requires_grad for b in wan.blocks for p in b.cross_attn.parameters()):
            raise ValueError('Native caption parameters stay frozen')

    def train(self, mode=True):
        super().train(mode)
        self.wan.eval()
        self.extractor.train(mode)
        return self

    def prepare_content(self, evidence, text, *, video_times, target_request,
                        source_tokens=None, mode='normal'):
        if mode not in self.modes:
            raise ValueError('Unknown physical intervention: ' + mode)
        if mode not in ('normal', 'off') and (self.training or torch.is_grad_enabled()):
            raise ValueError('Attribution controls are inference-only')
        text = text[0] if text.ndim == 3 and text.shape[0] == 1 else text
        if text.ndim != 2 or not 0 < len(text) <= self.wan.text_len:
            raise ValueError('Preserve the complete native caption')
        if (video_times.ndim != 2 or video_times.shape[0] != 1
                or video_times.shape[1] < 2 or not bool(torch.isfinite(video_times).all())
                or not bool((video_times[:, 1:] > video_times[:, :-1]).all())):
            raise ValueError('Use actual ordered complete-video timestamps')
        if not isinstance(target_request, str):
            raise TypeError('Record the actual target request separately')
        with torch.no_grad():
            padded = torch.cat((text, text.new_zeros(self.wan.text_len - len(text), text.shape[-1])))
            context = self.wan.text_embedding(padded[None])
        words = native = None
        present = any(str(s).strip() for s in evidence['relations']) and mode != 'off'
        if present:
            if (not isinstance(source_tokens, ReasoningTokens)
                    or source_tokens.reasoning != '\n'.join(evidence['relations'])):
                raise ValueError('Online source must match the complete original reasoning')
            native = evidence['native_condition'].detach().float()
            native = native[None] if native.ndim == 2 else native
            if native.shape != (1, source_tokens.word_indices.numel(), self.wan.dim):
                raise ValueError('Every original reasoning word must retain its native value')
            words = self.extractor(source_tokens)
        return dict(context=context, words=words, native_words=native,
                    video_times=video_times, mode=mode)

    def forward(self, noisy, sigma, content, *, checkpointing=None):
        from wan.modules.model import sinusoidal_embedding_1d
        if noisy.ndim != 5 or noisy.shape[0] != 1:
            raise ValueError('One complete video per microbatch')
        wan = self.wan
        if any(n % p for n, p in zip(noisy.shape[2:], wan.patch_size)):
            raise ValueError('Keep the original patch-aligned video canvas')
        sigma = torch.as_tensor(sigma, device=noisy.device, dtype=torch.float32).reshape(())
        if not bool(torch.isfinite(sigma)) or not 0 <= float(sigma) <= 1:
            raise ValueError('One ordinary diffusion coordinate for the complete video')
        wan.freqs = wan.freqs.to(noisy.device)
        state = wan.patch_embedding(noisy)
        geometry = tuple(state.shape[2:])
        if content['video_times'].shape != (1, geometry[0]):
            raise ValueError('Video-time metadata differs from the actual latent grid')
        state = state.flatten(2).transpose(1, 2)
        levels = (sigma * 1000).expand(1, math.prod(geometry))
        with torch.autocast(noisy.device.type, enabled=False):
            embedding = wan.time_embedding(
                sinusoidal_embedding_1d(wan.freq_dim, levels.flatten()).float()[None])
            modulation = wan.time_projection(embedding).unflatten(-1, (6, wan.dim))
        grid = torch.tensor([geometry], dtype=torch.long)
        lengths = torch.tensor([math.prod(geometry)], dtype=torch.long)
        active = content['words'] is not None
        time_encoding = video_time_encoding(state, geometry, content['video_times']) if active else None
        site_map = dict(zip(self.sites, self.physical_sites))
        use_checkpoint = self.checkpointing if checkpointing is None else bool(checkpointing)
        mode = 'normal' if content['mode'] == 'reasoning_swapped' else content['mode']
        for depth, native in enumerate(wan.blocks):
            if active and depth in site_map:
                function = site_map[depth]
                args = (native, state, modulation, lengths, grid, wan.freqs,
                        content['context'], content['words'], content['native_words'], time_encoding, mode)
            else:
                function = native
                args = (state, modulation, lengths, grid, wan.freqs, content['context'], None)
            state = (checkpoint(function, *args, use_reentrant=False)
                     if use_checkpoint and torch.is_grad_enabled() else function(*args))
        return wan.unpatchify(wan.head(state, embedding), grid)[0][None].float()

    @property
    def model_recipe(self):
        return dict(schema=self.schema, sites=list(self.sites), native_rank=self.native_rank,
            wan_dim=self.wan.dim, wan_layers=len(self.wan.blocks), patch_size=list(self.wan.patch_size),
            source=dict(width=self.extractor.width, depth=self.extractor.source_depth,
                        context='complete_reasoning_only', foundation_frozen=True,
                        copied_decoder_input='actual_pre_layer_hidden',
                        complete_reasoning_bidirectional=True, template=self.extractor.template),
            execution='one_native_block_conditioned_QK_and_native_FFN_features',
            selected_native_sa_ffn_full_training=True, native_caption_trainable=False,
            runtime_configuration=copy.deepcopy(getattr(self, 'cfg', None)))

    def learned_checkpoint(self, *, for_immediate_save=False):
        parameters = dict(self.named_parameters())
        return dict(model_recipe=copy.deepcopy(self.model_recipe), parameters={
            name: parameters[name].detach() if for_immediate_save
            else parameters[name].detach().cpu().clone() for name in self.learned_names})

    def load_learned_checkpoint(self, record):
        if set(record) != {'model_recipe', 'parameters'} or record['model_recipe'] != self.model_recipe:
            raise ValueError('Checkpoint architecture/configuration differs')
        params = dict(self.named_parameters())
        saved = record['parameters']
        if set(saved) != set(self.learned_names):
            raise ValueError('Checkpoint has missing or unexpected learned parameters')
        for name in self.learned_names:
            value, target = saved[name], params[name]
            if (value.shape != target.shape or value.dtype != target.dtype
                    or not bool(torch.isfinite(value).all())):
                raise ValueError('Invalid learned parameter: ' + name)
        with torch.no_grad():
            for name in self.learned_names:
                params[name].copy_(saved[name])
