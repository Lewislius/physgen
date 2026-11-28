"""Whole-explanation physical enhancement with repeated source reading.

MQ states are queries over the complete original explanation, not physical
events or objects. Each iteration rereads that immutable explanation. Its
returned content is a source read, never the learned query residual itself.
The independently copied Qwen block is trainable; the original Qwen is not.
"""
from dataclasses import dataclass
import copy

import torch
from torch import nn
from torch.nn import functional as F

from .physics_reading import trainable_weight_copy
from .wisa_labels import PHENOMENA


@dataclass(frozen=True)
class PhysicalExplanation:
    conditions: torch.Tensor
    condition_history: tuple[torch.Tensor, ...]
    complete_text_memory: torch.Tensor
    source_role: str
    knowledge_conditioned: bool = False


class WholeReasoningPhysicalEnhancement(nn.Module):
    """One Wan depth's private enhancement module, reused within its own loop.

    All attention projections, GQA dimensions, RMS norms and SwiGLU matrices
    are initialized from the actual Qwen decoder layer. This cross-attention
    adaptation consumes already position-aware Qwen states; it does not add
    fake video coordinates or interpret query indices as physical phases.
    """
    def __init__(self, source_layer, *, iterations=2, queries=64, concept_supervision=True):
        super().__init__()
        if not isinstance(iterations, int) or iterations < 1 or queries != 64:
            raise ValueError('Use positive recurrent depth and the actual physical64 bank')
        attention = source_layer.self_attn
        self.width = attention.q_proj.in_features
        self.head_dim = attention.head_dim
        self.heads = attention.q_proj.out_features // self.head_dim
        self.kv_heads = attention.k_proj.out_features // self.head_dim
        if (attention.q_proj.out_features != self.width
                or attention.k_proj.out_features != self.kv_heads * self.head_dim
                or attention.v_proj.out_features != self.kv_heads * self.head_dim
                or self.heads % self.kv_heads):
            raise ValueError('Preserve the actual source-layer grouped-query attention')
        self.iterations, self.queries = iterations, queries
        self.norm = copy.deepcopy(source_layer.input_layernorm).float().requires_grad_(True)
        self.ffn_norm = copy.deepcopy(source_layer.post_attention_layernorm).float().requires_grad_(True)
        self.ffn = copy.deepcopy(source_layer.mlp).float().requires_grad_(True)
        self.q_norm = copy.deepcopy(attention.q_norm).float().requires_grad_(True)
        self.k_norm = copy.deepcopy(attention.k_norm).float().requires_grad_(True)
        self.q = trainable_weight_copy(attention.q_proj)
        self.k = trainable_weight_copy(attention.k_proj)
        self.v = trainable_weight_copy(attention.v_proj)
        self.o = trainable_weight_copy(attention.o_proj)
        # There is no pretrained WISA classifier. This is a new, nonzero
        # initialized auxiliary head over the content actually used below.
        # No pooled vector is broadcast back into generation.
        device=attention.q_proj.weight.device
        # A private RNG scope keeps shared A/B initializers identical.
        # B neither constructs nor retains an unused annotation head.
        with torch.random.fork_rng(devices=[device] if device.type=='cuda' else []):
            self.concept_head=(nn.Linear(queries*self.width,len(PHENOMENA),bias=False,
                device=device,dtype=torch.float32) if concept_supervision else None)

    def _read(self, state, keys, values):
        query = self.q(self.norm(state)).unflatten(-1, (self.heads, self.head_dim))
        query = self.q_norm(query).transpose(1, 2)
        output = F.scaled_dot_product_attention(query, keys, values,
            dropout_p=0., is_causal=False, enable_gqa=self.heads != self.kv_heads)
        return self.o(output.transpose(1, 2).flatten(2))

    def forward(self, physical_queries, complete_text_memory, knowledge_conditions=None,
                complete_knowledge_memory=None,
                *, source_role='reasoning_only',iterations_override=None):
        iterations=self.iterations if iterations_override is None else iterations_override
        if iterations_override is not None and (self.training or iterations_override!=0):
            raise ValueError('Removing recurrent enhancement is an inference-only attribution control')
        if source_role not in ('reasoning_only', 'physical_knowledge_only'):
            raise ValueError('A physical explanation cannot consume the request-context view')
        if (physical_queries.ndim != 3 or complete_text_memory.ndim != 3
                or physical_queries.shape[0] != complete_text_memory.shape[0]
                or physical_queries.shape[1:] != (self.queries, self.width)
                or complete_text_memory.shape[-1] != self.width
                or complete_text_memory.shape[1] == 0):
            raise ValueError('Keep physical64 and the entire full-width source explanation')
        if knowledge_conditions is not None and (source_role != 'reasoning_only'
                or knowledge_conditions.ndim != 3
                or knowledge_conditions.shape != physical_queries.shape):
            raise ValueError('Optional physical knowledge is a separately read full-width explanation')
        if complete_knowledge_memory is not None and (knowledge_conditions is None
                or complete_knowledge_memory.ndim != 3
                or complete_knowledge_memory.shape[0] != physical_queries.shape[0]
                or complete_knowledge_memory.shape[-1] != self.width
                or complete_knowledge_memory.shape[1] == 0):
            raise ValueError('Retain the whole independently encoded physical-knowledge text')
        with torch.autocast(physical_queries.device.type, enabled=False):
            state = physical_queries.float()
            # Original foundation output, not a second trainable text path.
            memory = complete_text_memory.detach().float()
            normalized = self.norm(memory)
            keys = self.k(normalized).unflatten(-1, (self.kv_heads, self.head_dim))
            keys = self.k_norm(keys).transpose(1, 2)
            values = self.v(normalized).unflatten(-1, (self.kv_heads, self.head_dim)).transpose(1, 2)
            law_keys = law_values = None
            if knowledge_conditions is not None:
                # This text can also be supplied at inference. Its VALUES
                # participate in physical enhancement, selected by the actual
                # R read, rather than serving only as an auxiliary classifier.
                knowledge = knowledge_conditions.float()
                if complete_knowledge_memory is not None:
                    # Full law text stays available alongside its enhanced
                    # conditions. It never competes with caption tokens.
                    knowledge = torch.cat((complete_knowledge_memory.detach().float(),knowledge),1)
                knowledge = self.norm(knowledge)
                law_keys = self.k(knowledge).unflatten(-1, (self.kv_heads, self.head_dim))
                law_keys = self.k_norm(law_keys).transpose(1, 2)
                law_values = self.v(knowledge).unflatten(-1, (self.kv_heads, self.head_dim)).transpose(1, 2)
            def read_explanations(current):
                source = self._read(current, keys, values)
                if law_keys is not None:
                    # The current R selects applicable knowledge. The final
                    # Wan language carrier still comes from this clip's R.
                    return source + self._read(source, law_keys, law_values)
                return source
            content = read_explanations(state)
            history = [content]
            for _ in range(iterations):
                state = state + content
                state = state + self.ffn(self.ffn_norm(state))
                # Reread after the FFN too: its final update participates in
                # execution instead of leaving a dead last recurrent layer.
                content = read_explanations(state)
                history.append(content)
        return PhysicalExplanation(content, tuple(history), memory, source_role,
            knowledge_conditions is not None)

    def concept_loss(self, explanation, targets, available):
        """Source-video weak concepts supervise the full phys_law view only.

        A cropped clip's R need not contain every event in its source video.
        GT class labels never become generation inputs or expert selectors.
        Normalizing over iterations keeps this a single auxiliary objective.
        """
        if self.concept_head is None:
            raise ValueError('The no-phys_law variant has no annotation objective')
        if explanation.source_role != 'physical_knowledge_only':
            raise ValueError('Do not force source-video labels onto cropped-clip reasoning')
        expected = (explanation.conditions.shape[0], len(PHENOMENA))
        if targets.shape != expected or available.shape != expected:
            raise ValueError('Use the actual 17 qualitative targets and availability mask')
        if available.dtype != torch.bool:
            raise TypeError('Unavailable narrative fields must be explicitly marked unknown')
        with torch.autocast(explanation.conditions.device.type, enabled=False):
            logits = tuple(self.concept_head(value.flatten(1))
                           for value in explanation.condition_history)
            selected = available.to(device=logits[0].device)
            actual_targets = targets.to(device=logits[0].device, dtype=torch.float32)
            if not bool(selected.any()):
                return sum(value.sum()*0 for value in logits)
            if not bool(((actual_targets[selected] == 0) | (actual_targets[selected] == 1)).all()):
                raise ValueError('Available source labels are binary phenomena, not estimates')
            terms = [F.binary_cross_entropy_with_logits(value[selected], actual_targets[selected])
                     for value in logits]
            return torch.stack(terms).mean()
