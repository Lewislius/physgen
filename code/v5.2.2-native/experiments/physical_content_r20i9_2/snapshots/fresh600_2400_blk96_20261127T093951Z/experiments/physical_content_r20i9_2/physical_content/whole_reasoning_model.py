"""Whole-R-only physics with separate request-context query conditioning.

This is the new held IT9 architecture. The retired word-interaction candidate
and its completed GPU report are not validation of this model.
"""
import copy
from dataclasses import replace

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .model import SourcePhysicalWan
from .wan_base import WanVideoBase, install_native_lora
from .dual_context import WholeReasoningInputs, WholeReasoningExtraction
from .reasoning_physics import WholeReasoningPhysicalEnhancement
from .physical_fusion import PhysicalContentFusion, SemanticPhysicalReading
from .parallel_ffn import ParallelPhysicalFFN, native_and_physical_ffn
from .physical_association import PhysicalAssociationModule
from .video_time import video_time_encoding


class WholeReasoningPhysicalSite(nn.Module):
    def __init__(self, native, source_width):
        super().__init__()
        self.reader = SemanticPhysicalReading(native, source_width)
        self.ffn = ParallelPhysicalFFN(native)

    def forward(self, native, state, modulation, lengths, grid, freqs, context,
                source_addresses, physical_content, semantic_conditions,
                native_words, video_times, mode):
        shift, scale, gate, fs, fc, fg = (native.modulation.unsqueeze(0)
                                         + modulation.float()).unbind(2)
        features = native.norm1(state).float() * (1 + scale) + shift
        state = state.float() + native.self_attn(features, lengths, grid, freqs).float() * gate
        semantic = state + native.cross_attn(native.norm3(state), context, None)
        encoding = video_time_encoding(semantic, tuple(map(int, grid[0])), video_times)
        initial_vo = ((native.cross_attn.v.weight, native.cross_attn.o.weight)
                      if mode == 'physical_vo_initial' else None)
        read = self.reader(semantic, source_addresses, physical_content, native_words,
            semantic_conditions, time_encoding=encoding,
            mean_values=mode == 'source_mean_values', initial_vo=initial_vo)
        result, _, _ = native_and_physical_ffn(native, self.ffn, semantic, read, fs, fc, fg)
        return result, read


class WholeReasoningPhysicalWan(SourcePhysicalWan):
    schema = 'R20IT9-whole-R-dual64-physical-iteration-private-FFN-v1'
    modes = ('normal', 'off', 'source_mean_values', 'physical_vo_initial',
             'physical_context_mean', 'physical_association_off', 'first_association_off',
             'phys_law_off','physical_iterations_off')

    def __init__(self, wan, text_model, *, chat_template, queries=64, rank=32,
                 sites=(0,7,14,21,28), checkpointing=True, physical_iterations=2,
                 physical_knowledge_enabled=True):
        nn.Module.__init__(self)
        self.wan = wan.requires_grad_(False)
        self.physical_knowledge_enabled=bool(physical_knowledge_enabled)
        self.sites = tuple(sites)
        if (not self.sites or len(set(self.sites)) != len(self.sites)
                or any(depth < 0 or depth >= len(wan.blocks) for depth in self.sites)
                or wan.patch_size[0] != 1):
            raise ValueError('Use actual independent Wan depths and its native time patch')
        self.extractor = WholeReasoningExtraction(text_model, chat_template=chat_template,
            queries=queries, checkpointing=checkpointing)
        self.enhancements = nn.ModuleList([WholeReasoningPhysicalEnhancement(
            text_model.layers[-1], iterations=physical_iterations, queries=queries,
            concept_supervision=self.physical_knowledge_enabled) for _ in self.sites])
        self.fusions = nn.ModuleList([PhysicalContentFusion(text_model.layers[-1]) for _ in self.sites])
        self.physical_sites = nn.ModuleList([WholeReasoningPhysicalSite(wan.blocks[depth],
            self.extractor.width) for depth in self.sites])
        self.association_sites = tuple(depth+1 for depth in self.sites)
        if (any(depth >= len(wan.blocks) for depth in self.association_sites)
                or set(self.sites)&set(self.association_sites)):
            raise ValueError('A physical read conditions the following real native query')
        self.associations = nn.ModuleList([PhysicalAssociationModule(wan.blocks[depth])
                                          for depth in self.association_sites])
        self.lora_targets = install_native_lora(wan, rank)
        self.native_rank, self.checkpointing = int(rank), bool(checkpointing)
        self.physical_iterations = physical_iterations
        self.learned_names = tuple(name for name,p in self.named_parameters() if p.requires_grad)
        if any(name.startswith('extractor.foundation.') for name in self.learned_names):
            raise ValueError('Original Qwen weights must remain completely frozen')
        if any(p.requires_grad for block in wan.blocks for p in block.cross_attn.parameters()):
            raise ValueError('Native caption weights are separate from the trainable physical reader')

    def prepare_content(self, evidence, text, *, video_times, target_request,
                        source_tokens=None, mode='normal'):
        if mode not in self.modes:
            raise ValueError('Unknown whole-reasoning intervention')
        if mode not in ('normal','off') and (self.training or torch.is_grad_enabled()):
            raise ValueError('Source interventions are inference controls only')
        text = text[0] if text.ndim == 3 and text.shape[0] == 1 else text
        if text.ndim != 2 or not 0 < len(text) <= self.wan.text_len:
            raise ValueError('Keep the complete original caption input')
        if (video_times.ndim != 2 or video_times.shape[0] != 1 or video_times.shape[1] < 2
                or not bool(torch.isfinite(video_times).all())
                or not bool((video_times[:,1:] > video_times[:,:-1]).all())):
            raise ValueError('Keep actual ordered video presentation times')
        if not isinstance(target_request,str):
            raise TypeError('Pass the actual current request separately')
        with torch.no_grad():
            padded = torch.cat((text,text.new_zeros(self.wan.text_len-len(text),text.shape[1])))
            caption = self.wan.text_embedding(padded[None])
        present = any(str(line).strip() for line in evidence['relations']) and mode != 'off'
        sources, native, law_explanations = None, None, []
        if present:
            if not isinstance(source_tokens,WholeReasoningInputs):
                raise TypeError('Use the new separately encoded contextual and R-only inputs')
            if not self.physical_knowledge_enabled and (
                    source_tokens.knowledge is not None or 'phys_law' in evidence):
                raise ValueError('The no-phys_law variant must not consume law text')
            if (source_tokens.contextual.request_context != target_request
                    or source_tokens.physical.full_reasoning != '\n'.join(evidence['relations'])):
                raise ValueError('The physical source and actual semantic request changed')
            if mode=='phys_law_off':source_tokens=replace(source_tokens,knowledge=None)
            native = evidence['native_condition'].detach().float()
            if native.ndim == 2: native = native[None]
            if (native.ndim != 3 or native.shape[0] != 1 or native.shape[-1] != self.wan.dim
                    or native.shape[1] != source_tokens.physical.word_memory_indices.numel()):
                raise ValueError('Each original R address must match the same native language value')
            extracted = self.extractor(source_tokens)
            sources = []
            for enhancement,fusion in zip(self.enhancements,self.fusions):
                law = None
                if 'knowledge' in extracted:
                    law = enhancement(extracted['knowledge'],extracted['knowledge_text_memory'],
                        source_role='physical_knowledge_only',
                        iterations_override=0 if mode=='physical_iterations_off' else None)
                    law_explanations.append(law)
                args = (extracted['physical'],extracted['physical_text_memory'],
                    None if law is None else law.conditions,
                    None if law is None else law.complete_text_memory)
                physical = (checkpoint(enhancement,*args,use_reentrant=False)
                    if self.checkpointing and torch.is_grad_enabled() else enhancement(*args,
                        iterations_override=0 if mode=='physical_iterations_off' else None))
                args = (extracted['reasoning_word_memory'],physical)
                addresses,content = (checkpoint(fusion,*args,use_reentrant=False)
                    if self.checkpointing and torch.is_grad_enabled() else fusion(*args))
                if mode == 'physical_context_mean':
                    content = content.mean(1,keepdim=True).expand_as(content)
                    addresses = extracted['reasoning_word_memory']+content
                sources.append((addresses,content,extracted['contextual']))
        return dict(context=caption,source=sources,native_words=native,
            video_times=video_times,mode=mode,law_explanations=law_explanations)

    def source_concept_loss(self, content, targets, available):
        if not self.physical_knowledge_enabled:
            raise ValueError('No law or WISA labels participate in this variant')
        explanations = content['law_explanations']
        if not explanations:
            raise ValueError('A source-label objective needs its complete phys_law training view')
        return torch.stack([module.concept_loss(explanation,targets,available)
            for module,explanation in zip(self.enhancements,explanations)]).mean()

    @property
    def model_recipe(self):
        return dict(schema=self.schema,sites=list(self.sites),native_rank=self.native_rank,
            physical_knowledge_enabled=self.physical_knowledge_enabled,
            association_sites=list(self.association_sites),
            source_recipe=self.extractor.source_recipe(),
            physical_iterations=self.physical_iterations,
            physical_enhancement='private full-width copied Qwen block; reread complete R every iteration',
            source_fusion='whole-R conditions align to matching native R values; no word-to-word attention',
            semantic_context='separate contextual64 conditions physical queries only; no execution values',
            source_values='learned same-depth V(native_R_value * E(whole_R_condition)); native-initialized O',
            weak_labels=('source-video q0/q1/q2 supervise complete phys_law view only; no GT generation input'
                if self.physical_knowledge_enabled else 'none; no law annotations or concept heads'),
            physical_knowledge=('complete phys_law text and enhanced conditions enter R-selected knowledge attention'
                if self.physical_knowledge_enabled else 'disabled in training and inference'),
            fusion='independent native-initialized physical FFN conditional-minus-current-reference',
            feedback_integrated=False,native_caption_trainable=False,
            wan_dim=int(self.wan.dim),wan_layers=len(self.wan.blocks),patch_size=list(self.wan.patch_size),
            runtime_configuration=copy.deepcopy(getattr(self,'cfg',None)))
