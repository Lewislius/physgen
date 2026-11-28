"""Enhance each selected layer's input H before its native video attention."""
import copy
from dataclasses import replace

import torch
from torch import nn

from .model import SourcePhysicalWan
from .dual_context import WholeReasoningInputs, WholeReasoningExtraction
from .aligned_source import StatePhysicalExtraction
from .state_physics import StatePhysicalEnhancement, VideoPhysicsFeedback
from .physical_fusion import PhysicalContentFusion, SemanticPhysicalReading
from .parallel_ffn import ParallelPhysicalFFN
from .semantic_fusion import SemanticPhysicsFusion
from .video_time import video_time_encoding
from .wan_base import install_native_lora


class StatePhysicalSite(nn.Module):
    uses_patch_history = True

    def __init__(self, native, source_layer, *, iterations, use_phys_law, text_embedding):
        super().__init__()
        self.enhancement = StatePhysicalEnhancement(source_layer,
            iterations=iterations, use_phys_law=use_phys_law)
        self.feedback = VideoPhysicsFeedback(native, source_layer)
        self.fusion = PhysicalContentFusion(source_layer)
        self.reader = SemanticPhysicalReading(native, source_layer.self_attn.q_proj.in_features)
        self.semantic_fusion = SemanticPhysicsFusion(native, text_embedding)
        self.ffn = ParallelPhysicalFFN(native)

    def forward(self, native, state, modulation, lengths, grid, freqs, context,
                physical_queries, reasoning_memory, word_addresses, semantic_conditions,
                law_memory, caption_tokens, text_embedding, input_patches, native_words, video_times, mode):
        shift, scale, gate, fs, fc, fg = (
            native.modulation.unsqueeze(0) + modulation.float()).unbind(2)
        frames = int(grid[0, 0])
        if state.shape[0] != 1 or state.shape[1] % frames:
            raise ValueError('Keep the original time-major complete video token grid')
        feedback_enabled = mode not in ('physical_feedback_off', 'physical_iterations_off')
        video_keys, video_values = (self.feedback.prepare_video(
            input_patches, shift, scale, frames, video_times)
            if feedback_enabled else (None, None))
        explanation = self.enhancement(physical_queries, reasoning_memory, law_memory,
            frames, self.feedback, video_keys, video_values,
            feedback_enabled=feedback_enabled,
            video_times=video_times,
            joint_process=mode != 'physical_temporal_evidence_off',
            enhancement_enabled=mode != 'physical_content_enhancement_off',
            iterations_override=0 if mode == 'physical_iterations_off' else None)
        addresses, content = self.fusion(word_addresses.expand(frames, -1, -1), explanation)
        if mode == 'physical_context_mean':
            content = content.mean(1, keepdim=True).expand_as(content)
            addresses = word_addresses.expand(frames, -1, -1) + content
        spatial = state.shape[1] // frames
        encoding = video_time_encoding(state, tuple(map(int, grid[0])), video_times)
        initial_vo = ((native.cross_attn.v.weight, native.cross_attn.o.weight)
                      if mode == 'physical_vo_initial' else None)
        # Time is a batch axis only for source reading. Native video attention,
        # diffusion and the final prediction still process the entire video.
        read = self.reader(state.reshape(frames, spatial, -1), addresses, content,
            native_words.expand(frames, -1, -1),
            semantic_conditions.expand(frames, -1, -1),
            time_encoding=encoding.reshape(frames, spatial, -1),
            mean_values=mode == 'source_mean_values', initial_vo=initial_vo)
        read = read.reshape_as(state)
        # This is the physical INPUT to the entire corresponding Wan block.
        # The expert computes a state-dependent response with its own current
        # pretrained-initialized FFN. No raw/global text vector is written.
        physical_hidden = self.ffn(state, read, fs, fc, fg)
        hidden_enabled = mode not in ('physical_hidden_off', 'physical_ffn_off')
        hidden = state.float() + physical_hidden if hidden_enabled else state.float()
        # The native Q/K/V/O, residual and subsequent FFN all consume H_phys.
        # Physics is not postponed to a later depth or added after this FFN.
        # Preserve the native BF16 normalization reference. Promoting an
        # unchanged BF16 H to FP32 before norm would change the base model
        # even at zero physics. Add the actual FP32 normalization response.
        normalized = native.norm1(state).float()
        if hidden_enabled:
            with torch.autocast(state.device.type, enabled=False):
                normalized = normalized + (native.norm1(hidden)
                    - native.norm1(state.float()))
        features = normalized * (1 + scale) + shift
        attended = hidden + native.self_attn(features, lengths, grid, freqs).float() * gate
        semantic = attended + native.cross_attn(native.norm3(attended), context, None)
        if mode != 'semantic_physical_fusion_off':
            semantic = semantic + self.semantic_fusion(native, text_embedding, self.reader,
                attended, context, caption_tokens, addresses, content, native_words)
        output = semantic + native.ffn(
            native.norm2(semantic).float() * (1 + fc) + fs).float() * fg
        return output, None


class StatePhysicalWan(SourcePhysicalWan):
    schema = 'R20IT9.2-history-conditioned-physical-hidden-v6'
    modes = ('normal', 'off', 'source_mean_values', 'reasoning_swapped',
             'reasoning_swapped_no_law',
             'physical_reasoning_swapped', 'physical_reasoning_swapped_no_law',
             'physical_vo_initial', 'physical_context_mean',
             'physical_feedback_off', 'physical_temporal_evidence_off',
             'physical_hidden_off', 'physical_ffn_off',
             'physical_content_enhancement_off', 'semantic_physical_fusion_off',
             'phys_law_off', 'physical_iterations_off')

    def __init__(self, wan, text_model, *, chat_template, queries=64, rank=32,
                 sites=(0, 7, 14, 21, 28), checkpointing=True,
                 physical_iterations=2, physical_knowledge_enabled=True):
        nn.Module.__init__(self)
        self.wan = wan.requires_grad_(False)
        self.sites = tuple(sites)
        # The inherited whole-video dispatcher has no following-layer work.
        self.association_sites = ()
        self.physical_knowledge_enabled = bool(physical_knowledge_enabled)
        if (queries != 64 or physical_iterations != 2
                or len(set(self.sites)) != len(self.sites)
                or not self.sites or wan.patch_size[0] != 1
                or any(depth < 0 or depth >= len(wan.blocks) for depth in self.sites)):
            raise ValueError('Use actual independent IT9 depths, dual64 and two physical rounds')
        original = WholeReasoningExtraction(text_model, chat_template=chat_template,
            queries=queries, checkpointing=checkpointing)
        self.extractor = StatePhysicalExtraction(original)
        self.physical_sites = nn.ModuleList([StatePhysicalSite(wan.blocks[depth],
            text_model.layers[-1], iterations=physical_iterations,
            use_phys_law=self.physical_knowledge_enabled,
            text_embedding=wan.text_embedding) for depth in self.sites])
        self.lora_targets = install_native_lora(wan, rank)
        self.native_rank = int(rank)
        self.physical_iterations = physical_iterations
        self.checkpointing = bool(checkpointing)
        self.learned_names = tuple(name for name, p in self.named_parameters() if p.requires_grad)
        if any(name.startswith('extractor.foundation.') for name in self.learned_names):
            raise ValueError('The original Qwen remains frozen')
        if any(p.requires_grad for b in wan.blocks for p in b.cross_attn.parameters()):
            raise ValueError('The native caption parameters remain independent of physics')

    def prepare_content(self, evidence, text, *, video_times, target_request,
                        source_tokens=None, mode='normal'):
        if mode not in self.modes:
            raise ValueError('Use a declared actual IT9.2 intervention')
        if mode not in ('normal', 'off') and (self.training or torch.is_grad_enabled()):
            raise ValueError('These interventions are inference controls only')
        text = text[0] if text.ndim == 3 and text.shape[0] == 1 else text
        if text.ndim != 2 or not 0 < len(text) <= self.wan.text_len:
            raise ValueError('Keep the complete actual native caption input')
        if (video_times.ndim != 2 or video_times.shape[0] != 1
                or video_times.shape[1] < 2 or not bool(torch.isfinite(video_times).all())
                or not bool((video_times[:, 1:] > video_times[:, :-1]).all())):
            raise ValueError('Use actual ordered complete-video latent timestamps')
        if not isinstance(target_request, str):
            raise TypeError('Keep the actual request separate from physical values')
        with torch.no_grad():
            padded = torch.cat((text, text.new_zeros(self.wan.text_len - len(text), text.shape[1])))
            caption = self.wan.text_embedding(padded[None])
        present = any(str(line).strip() for line in evidence['relations']) and mode != 'off'
        source, native = None, None
        if present:
            if not isinstance(source_tokens, WholeReasoningInputs):
                raise TypeError('Use independent request-context and R-only source inputs')
            if (source_tokens.contextual.request_context != target_request
                    or source_tokens.physical.full_reasoning != '\n'.join(evidence['relations'])):
                raise ValueError('The source no longer matches the complete current explanation')
            if not self.physical_knowledge_enabled and (
                    source_tokens.knowledge is not None or 'phys_law' in evidence):
                raise ValueError('A law-free configuration cannot consume physical knowledge')
            if mode in ('phys_law_off', 'reasoning_swapped_no_law', 'physical_reasoning_swapped_no_law'):
                source_tokens = replace(source_tokens, knowledge=None)
            native = evidence['native_condition'].detach().float()
            if native.ndim == 2:
                native = native[None]
            if (native.ndim != 3 or native.shape[0] != 1 or native.shape[-1] != self.wan.dim
                    or native.shape[1] != source_tokens.physical.word_memory_indices.numel()):
                raise ValueError('Keep each complete R word and its matching native language value')
            extracted = self.extractor(source_tokens,
                physical_reasoning_intervention=mode in ('physical_reasoning_swapped',
                                                         'physical_reasoning_swapped_no_law'))
            shared_inputs = (extracted['physical'], extracted['physical_text_memory'],
                extracted['reasoning_word_memory'], extracted['contextual'],
                extracted.get('knowledge_text_memory'), text.detach()[None],
                self.wan.text_embedding)
            source = [shared_inputs for _ in self.sites]
        return dict(context=caption, source=source, native_words=native,
                    video_times=video_times, mode=mode)

    @property
    def model_recipe(self):
        return dict(schema=self.schema, sites=list(self.sites),
            native_rank=self.native_rank,
            physical_knowledge_enabled=self.physical_knowledge_enabled,
            source_recipe=self.extractor.source_recipe(),
            physical_iterations=self.physical_iterations,
            physical_enhancement='complete R/law evidence plus current-state conditional-minus-reference pretrained FFN response; final enhanced content is executed',
            core_modules=['physical_knowledge_extraction', 'causal_process_enhancement',
                          'semantic_physical_fusion', 'physical_execution'],
            physical_feedback='current frame then strictly earlier frames of the noisy input patches; the first frame uses its own evidence in both rounds. Wan hidden states ground the resulting R/law content at the actual generation site',
            source_fusion='time-specific enhanced physical responses and matching native R carrier; no frame pooling',
            semantic_physical_fusion='same enhanced physical memory conditions actual caption tokens through frozen native text embedding and native caption V/O; original caption queries/keys preserved; padding excluded',
            injection_order='layer input H -> complete R/law enhancement and state-dependent FFN fusion -> H_phys -> same native self-attention, caption attention and FFN',
            physical_hidden='H_phys = H + independent same-depth native-initialized physical FFN response; no raw text-vector write, following-layer Q/V, extra output gain or post-native-FFN residual',
            physical_FFN='pre-attention hidden fusion, using the same current private FFN for conditioned and reference responses',
            native_caption_trainable=False, concept_classification=False,
            wan_dim=int(self.wan.dim), wan_layers=len(self.wan.blocks),
            patch_size=list(self.wan.patch_size),
            runtime_configuration=copy.deepcopy(getattr(self, 'cfg', None)))
