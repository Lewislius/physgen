"""IT9.2 physical reasoning uses the current video state and complete law.

Video evidence conditions both the next reasoning read and its physical
response. Complete R/law drive a matched conditional FFN response; there is
no source-free video-value writeback, frame pooling, or extra query family.
"""
import copy

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .reasoning_physics import PhysicalExplanation, WholeReasoningPhysicalEnhancement
from .video_time import video_time_encoding


class PhysicalLawReading(nn.Module):
    """A site's independent, pretrained reading of the complete law text."""

    def __init__(self, source_layer):
        super().__init__()
        attention = source_layer.self_attn
        self.width = attention.q_proj.in_features
        self.head_dim = attention.head_dim
        self.heads = attention.q_proj.out_features // self.head_dim
        self.kv_heads = attention.k_proj.out_features // self.head_dim
        self.query_norm = copy.deepcopy(source_layer.input_layernorm).float().requires_grad_(True)
        self.text_norm = copy.deepcopy(source_layer.input_layernorm).float().requires_grad_(True)
        for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'q_norm', 'k_norm'):
            setattr(self, name, copy.deepcopy(getattr(attention, name)).float().requires_grad_(True))
        if self.heads % self.kv_heads:
            raise ValueError('Preserve the actual Qwen grouped-query attention')

    def prepare(self, complete_text):
        if complete_text.ndim != 3 or complete_text.shape[0] != 1 or not complete_text.shape[1]:
            raise ValueError('Keep one complete immutable law explanation')
        normalized = self.text_norm(complete_text.detach().float())
        key = self.k_norm(self.k_proj(normalized).unflatten(
            -1, (self.kv_heads, self.head_dim))).transpose(1, 2)
        value = self.v_proj(normalized).unflatten(
            -1, (self.kv_heads, self.head_dim)).transpose(1, 2)
        return key, value

    def forward(self, state, keys, values):
        query = self.q_proj(self.query_norm(state)).unflatten(
            -1, (self.heads, self.head_dim))
        query = self.q_norm(query).transpose(1, 2)
        selected = F.scaled_dot_product_attention(query,
            keys.expand(state.shape[0], -1, -1, -1),
            values.expand(state.shape[0], -1, -1, -1), dropout_p=0.,
            is_causal=False, enable_gqa=self.heads != self.kv_heads)
        return self.o_proj(selected.transpose(1, 2).flatten(2))


class VideoPhysicsFeedback(nn.Module):
    """Physical content selects video evidence, which updates only a query.

This is ordinary full-width cross-attention. The Qwen-to-Wan query bridge is
a newly learned cross-model map, not claimed to be a pretrained alignment.
Video K/V and norms start from this site's actual native Wan attention.
"""

    def __init__(self, native_block, source_layer):
        super().__init__()
        attention = native_block.self_attn
        self.video_width = native_block.dim
        self.source_width = source_layer.self_attn.q_proj.in_features
        self.heads, self.head_dim = attention.num_heads, attention.head_dim
        device = attention.q.weight.device
        self.source_norm = copy.deepcopy(source_layer.input_layernorm).float().requires_grad_(True)
        self.video_norm = copy.deepcopy(native_block.norm1).float().requires_grad_(False)
        self.query = nn.Linear(self.source_width, self.video_width, bias=False,
                               device=device, dtype=torch.float32)
        nn.init.xavier_uniform_(self.query.weight)
        self.key = copy.deepcopy(attention.k).float().requires_grad_(True)
        self.value = copy.deepcopy(attention.v).float().requires_grad_(True)
        self.query_norm = copy.deepcopy(attention.norm_q).float().requires_grad_(True)
        self.key_norm = copy.deepcopy(attention.norm_k).float().requires_grad_(True)
        self.output = nn.Linear(self.video_width, self.source_width, bias=False,
                               device=device, dtype=torch.float32)
        # Use the two directions of the same new cross-model basis at startup.
        # The learned execution-value projection already gives native equality.
        # A second zero here postpones learning which video evidence to use.
        with torch.no_grad():
            self.output.weight.copy_(self.query.weight.T)

    def time_coordinates(self, video_times, frames, reference):
        return video_time_encoding(reference.new_empty((1, 0, self.video_width)),
                                   (frames, 1, 1), video_times)[0]

    def prepare_video(self, state, shift, scale, frames, video_times=None):
        if (state.ndim != 3 or state.shape[0] != 1
                or state.shape[-1] != self.video_width or frames < 1
                or state.shape[1] % frames):
            raise ValueError('Keep every spatial position of the actual complete video')
        with torch.autocast(state.device.type, enabled=False):
            features = self.video_norm(state.float()) * (1 + scale.float()) + shift.float()
            spatial = state.shape[1] // frames
            shape = (frames, spatial, self.heads, self.head_dim)
            raw_key = self.key(features)
            if video_times is not None:
                coordinates = self.time_coordinates(video_times, frames, features)
                raw_key = raw_key + coordinates.repeat_interleave(spatial, 0)[None]
            key = self.key_norm(raw_key).reshape(shape).transpose(1, 2)
            value = self.value(features).reshape(shape).transpose(1, 2)
        return key, value

    def forward(self, physical_content, video_keys, video_values, *,
                video_times=None, joint_process=False):
        if (physical_content.ndim != 3 or physical_content.shape[0] != video_keys.shape[0]
                or physical_content.shape[-1] != self.source_width):
            raise ValueError('Use one physical-query view per real latent time position')
        with torch.autocast(physical_content.device.type, enabled=False):
            query = self.query(self.source_norm(physical_content.float()))
            if video_times is not None:
                query = query + self.time_coordinates(
                    video_times, physical_content.shape[0], query)[:, None]
            query = self.query_norm(query)
            query = query.unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)
            if joint_process:
                if video_times is None:
                    raise ValueError('Joint process reading requires actual video times')
                frames, _, _, _ = query.shape
                spatial = video_keys.shape[2]
                whole_key = video_keys.permute(1, 0, 2, 3).reshape(
                    1, self.heads, -1, self.head_dim)
                whole_value = video_values.permute(1, 0, 2, 3).reshape_as(whole_key)

                def attend(q, k, v):
                    return F.scaled_dot_product_attention(q, k, v,
                        dropout_p=0., is_causal=False)

                pieces = []
                for frame in range(frames):
                    # Round one already read the current observation. Round
                    # two grounds it in prior observations. At frame zero
                    # only the initial observation is available.
                    end = max(frame, 1) * spatial
                    args = (query[frame:frame+1], whole_key[:, :, :end], whole_value[:, :, :end])
                    if self.training and torch.is_grad_enabled():
                        piece = checkpoint(attend, *args,
                            use_reentrant=False, preserve_rng_state=False)
                    else:
                        piece = attend(*args)
                    pieces.append(piece)
                evidence = torch.cat(pieces, dim=0)
            else:
                evidence = F.scaled_dot_product_attention(query, video_keys, video_values,
                    dropout_p=0., is_causal=False)
            evidence = evidence.transpose(1, 2).flatten(2)
            return self.output(evidence)


class StatePhysicalEnhancement(WholeReasoningPhysicalEnhancement):
    """Convert complete R/law into an executed, current-state physical response."""

    def __init__(self, source_layer, *, iterations=2, queries=64, use_phys_law=True):
        super().__init__(source_layer, iterations=iterations, queries=queries,
                         concept_supervision=False)
        self.law = PhysicalLawReading(source_layer) if use_phys_law else None

    def enhance_content(self, state, evidence):
        """The existing pretrained FFN processes content, not just a query.

        Both evaluations use the same current parameters and stay in the
        gradient graph. Without R/law evidence the response is exactly zero,
        including after parameter updates. The resulting enhanced content is
        returned to actual fusion/execution, rather than discarded by a last
        text reread. No new output gain or second physical FFN is introduced.
        """
        if state.shape != evidence.shape:
            raise ValueError('Enhance the actual same-position physical content')
        with torch.autocast(state.device.type, enabled=False):
            reference = self.ffn(self.ffn_norm(state.float()))
            conditioned = self.ffn(self.ffn_norm(state.float() + evidence.float()))
            return evidence.float() + (conditioned - reference)

    def forward(self, physical_queries, complete_text_memory, complete_law_memory,
                frames, feedback, video_keys, video_values, *, feedback_enabled=True,
                enhancement_enabled=True, iterations_override=None,
                video_times=None, joint_process=True):
        iterations = self.iterations if iterations_override is None else iterations_override
        if iterations_override is not None and (self.training or iterations_override != 0):
            raise ValueError('Loop removal is an inference-only control')
        if (physical_queries.ndim != 3 or physical_queries.shape != (1, self.queries, self.width)
                or complete_text_memory.ndim != 3 or complete_text_memory.shape[0] != 1
                or complete_text_memory.shape[-1] != self.width or not complete_text_memory.shape[1]
                or not isinstance(frames, int) or frames < 1):
            raise ValueError('Keep physical64 and all original explanation features')
        if complete_law_memory is not None and self.law is None:
            raise ValueError('The no-law configuration must not receive law features')
        with torch.autocast(physical_queries.device.type, enabled=False):
            state = physical_queries.float().expand(frames, -1, -1)
            memory = complete_text_memory.detach().float()
            normalized = self.norm(memory)
            keys = self.k_norm(self.k(normalized).unflatten(
                -1, (self.kv_heads, self.head_dim))).transpose(1, 2)
            values = self.v(normalized).unflatten(
                -1, (self.kv_heads, self.head_dim)).transpose(1, 2)
            keys = keys.expand(frames, -1, -1, -1)
            values = values.expand(frames, -1, -1, -1)
            # Projection is evaluated once, keeping the same gradient graph
            # for every applicable-law read in the recurrent enhancement.
            law_values = None if complete_law_memory is None else self.law.prepare(complete_law_memory)

            def read_explanations(current):
                reasoning = self._read(current, keys, values)
                if law_values is None:
                    evidence = reasoning
                else:
                    evidence = reasoning + self.law(current + reasoning, *law_values)
                return (self.enhance_content(current, evidence)
                        if enhancement_enabled else evidence)

            content = read_explanations(state)
            history = [content]
            for round_index in range(iterations):
                state = state + content
                if feedback_enabled:
                    # Video evidence alone cannot become execution content:
                    # the next read and conditional physical response require R/law.
                    state = state + feedback(content, video_keys, video_values,
                        video_times=video_times,
                        joint_process=joint_process and round_index == iterations - 1)
                content = read_explanations(state)
                history.append(content)
        return PhysicalExplanation(content, tuple(history), memory, 'reasoning_only',
                                   law_values is not None)
