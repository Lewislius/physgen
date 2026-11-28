"""Shared frozen-Qwen extraction, private physical enhancement and FFN response."""
import copy

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .wan_base import WanVideoBase, PhysicalSite, install_native_lora
from .source_encoder import PhysicalInformationExtraction
from .source_enhancement import PhysicalEnhancementModule
from .physical_association import PhysicalAssociationModule


class SourcePhysicalWan(WanVideoBase):
    schema = 'R20IT9-frozen-Qwen-MQ64-physical-enhancement-private-FFN-v1'
    modes = ('normal', 'off', 'source_mean_values', 'metaquery_off',
             'physical_vo_initial', 'physical_context_mean',
             'physical_association_off', 'first_association_off')

    def __init__(self, wan, text_model, *, chat_template, queries=64, rank=32,
                 sites=(0, 7, 14, 21, 28), checkpointing=True):
        nn.Module.__init__(self)
        self.wan = wan.requires_grad_(False)
        self.sites = tuple(sites)
        if (not self.sites or len(set(self.sites)) != len(self.sites)
                or any(depth < 0 or depth >= len(wan.blocks) for depth in self.sites)
                or wan.patch_size[0] != 1):
            raise ValueError('Use independent actual Wan depths and its native time patch')
        self.extractor = PhysicalInformationExtraction(text_model,
            chat_template=chat_template, queries=queries, checkpointing=checkpointing)
        self.association_sites = tuple(depth+1 for depth in self.sites)
        if (any(depth >= len(wan.blocks) for depth in self.association_sites)
                or set(self.sites) & set(self.association_sites)):
            raise ValueError('Each source site needs its immediately following native query')
        self.enhancements = nn.ModuleList([
            PhysicalEnhancementModule(text_model.layers[-1]) for _ in self.sites])
        self.physical_sites = nn.ModuleList([
            PhysicalSite(wan.blocks[depth], self.extractor.width) for depth in self.sites])
        self.associations = nn.ModuleList([
            PhysicalAssociationModule(wan.blocks[depth]) for depth in self.association_sites])
        self.lora_targets = install_native_lora(wan, rank)
        self.native_rank = int(rank)
        self.checkpointing = bool(checkpointing)
        self.learned_names = tuple(name for name, parameter in self.named_parameters()
                                   if parameter.requires_grad)
        if any(name.startswith('extractor.foundation.') for name in self.learned_names):
            raise ValueError('Qwen itself must remain entirely frozen')
        if any(p.requires_grad for b in wan.blocks for p in b.cross_attn.parameters()):
            raise ValueError('Physical reader V/O do not unfreeze native caption projections')

    def train(self, mode=True):
        nn.Module.train(self, mode)
        self.wan.eval()
        self.extractor.train(mode)
        return self

    def prepare_content(self, evidence, text, *, video_times, target_request,
                        source_tokens=None, mode='normal'):
        if mode not in self.modes:
            raise ValueError('Unknown physical intervention')
        if mode not in ('normal', 'off') and (self.training or torch.is_grad_enabled()):
            raise ValueError('These source interventions are inference controls only')
        text = text[0] if text.ndim == 3 and text.shape[0] == 1 else text
        if text.ndim != 2 or not 0 < len(text) <= self.wan.text_len:
            raise ValueError('Keep the complete native caption input')
        if (video_times.ndim != 2 or video_times.shape[0] != 1 or video_times.shape[1] < 2
                or not bool(torch.isfinite(video_times).all())
                or not bool((video_times[:, 1:] > video_times[:, :-1]).all())):
            raise ValueError('Use actual ordered latent presentation times')
        if not isinstance(target_request, str):
            raise TypeError('Pass the actual target request separately from physical evidence')
        with torch.no_grad():
            padded = torch.cat((text, text.new_zeros(self.wan.text_len-len(text), text.shape[1])))
            caption = self.wan.text_embedding(padded[None])
        present = any(str(line).strip() for line in evidence['relations']) and mode != 'off'
        source, native = None, None
        if present:
            if source_tokens is None:
                raise ValueError('The full reasoning needs its original-word mapping')
            seconds = float(video_times[0, -1] - video_times[0, 0])
            if (source_tokens.reasoning != '\n'.join(evidence['relations'])
                    or source_tokens.target_request != target_request
                    or abs(source_tokens.presentation_seconds-seconds) > 1e-5):
                raise ValueError('Reasoning tokens changed the target request or actual time interval')
            native = evidence['native_condition'].detach().float()
            if native.ndim == 2:
                native = native[None]
            if (native.ndim != 3 or native.shape[0] != 1 or native.shape[1] == 0
                    or native.shape[-1] != self.wan.dim
                    or source_tokens.word_indices.numel() != native.shape[1]):
                raise ValueError('Every actual reasoning word needs its corresponding native value')
            words, mq = self.extractor(source_tokens)
            source = []
            for enhancement in self.enhancements:
                if mode == 'metaquery_off':
                    # Attribution only: complete unenhanced R remains. This
                    # removes MQ + enhancement, not the physical FFN/reader.
                    addresses, physical = words, words
                else:
                    addresses, physical = (checkpoint(enhancement, words, mq, use_reentrant=False)
                        if self.checkpointing and torch.is_grad_enabled()
                        else enhancement(words, mq))
                if mode == 'physical_context_mean':
                    physical = physical.mean(1, keepdim=True).expand_as(physical)
                    addresses = words + physical
                source.append((addresses, physical))
            expected = (1, native.shape[1], self.extractor.width)
            if any(a.shape != expected or p.shape != expected for a, p in source):
                raise ValueError('Keep the complete matching word sequence at all five sites')
        return dict(context=caption, source=source, native_words=native,
                    video_times=video_times, mode=mode)

    @property
    def model_recipe(self):
        return dict(schema=self.schema, sites=list(self.sites), native_rank=self.native_rank,
            association_sites=list(self.association_sites),
            association='same R read conditions the next real native query, native K/V/O retained',
            query_normalization='native precision reference plus FP32 conditional norm response',
            source_recipe=self.extractor.source_recipe(),
            enhancement='independent pretrained GQA: each R word reads actual other R words, MQ conditions relation scores',
            enhancement_extra_rope=False, native_caption_trainable=False,
            source_values='V(native_R_word * E(selected_actual_R_content)); learned physical V/O',
            fusion='separate native FFN plus current private FFN conditional-minus-reference',
            wan_dim=int(self.wan.dim), wan_layers=len(self.wan.blocks),
            patch_size=list(self.wan.patch_size),
            runtime_configuration=copy.deepcopy(getattr(self, 'cfg', None)))

    def learned_checkpoint(self, *, for_immediate_save=False):
        parameters = dict(self.named_parameters())
        return dict(model_recipe=copy.deepcopy(self.model_recipe), parameters={
            name: (parameters[name].detach() if for_immediate_save else parameters[name].detach().cpu().clone())
            for name in self.learned_names})

    def load_learned_checkpoint(self, state):
        if not isinstance(state, dict) or set(state) != {'model_recipe', 'parameters'}:
            raise ValueError('Restore learned weights together with the complete source/fusion recipe')
        if state['model_recipe'] != self.model_recipe:
            raise ValueError('Checkpoint and current extraction/fusion configuration differ')
        parameters = dict(self.named_parameters())
        expected = {name: parameters[name] for name in self.learned_names}
        saved = state['parameters']
        if not isinstance(saved, dict) or set(saved) != set(expected):
            raise ValueError('The complete learned parameter set differs')
        for name, parameter in expected.items():
            value = saved[name]
            if (not isinstance(value, torch.Tensor) or value.shape != parameter.shape
                    or value.dtype != parameter.dtype or not bool(torch.isfinite(value).all())):
                raise ValueError('Invalid learned parameter: '+name)
        with torch.no_grad():
            for name, parameter in expected.items():
                parameter.copy_(saved[name])
