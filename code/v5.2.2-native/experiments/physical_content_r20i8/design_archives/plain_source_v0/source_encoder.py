"""Provisional physical extraction module; not a submitted IT8 architecture.

One frozen Qwen language prefix, private late-layer adapters at each Wan site,
and every original reasoning word retained. No image input, request value row,
query slots, generated text, teacher target, or feature-cache preprocessing.

Frozen base storage can be shared without sharing a learned parameter. No
mutable adapter selector is used during checkpoint recomputation. The neutral
Wan interface and the final fusion module are deliberately outside this file.
"""
import copy
import math
import re

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class FrozenProjection(nn.Module):
    """Frozen native matrix multiply, with FP32 output for the residual stream."""

    def __init__(self, base):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError('Use an unadapted official Qwen projection')
        self.base = base.requires_grad_(False)

    def forward(self, features):
        with torch.autocast(features.device.type, enabled=False):
            return F.linear(features.to(self.base.weight.dtype), self.base.weight,
                            self.base.bias).float()


class PhysicalLanguageAdapter(FrozenProjection):
    """Full-width features with a rank-r weight update retained in FP32."""

    def __init__(self, base, rank, alpha):
        super().__init__(base)
        if rank < 1 or alpha <= 0:
            raise ValueError('A positive adapter rank and scale are required')
        self.scale = float(alpha)/rank
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features,
            device=base.weight.device, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank,
            device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, features):
        with torch.autocast(features.device.type, enabled=False):
            native = super().forward(features)
            change = F.linear(F.linear(features.float(), self.lora_a), self.lora_b)
            # Do not cast change to BF16 before adding it. A nonzero gradient
            # alone would not show whether a small adapter actually executed.
            return native + self.scale*change


class ReasoningPhysicalExtractor(nn.Module):
    """Private learned tail parameters, shared immutable language foundation.

    The original Qwen remains the loading/ownership root for all frozen base
    tensors. Tail module structures are separate, and every A/B parameter is
    private. Q/K/V all return FP32 so attention never mixes Q/K and V dtypes.
    Frozen gate_proj keeps the checkpoint's SwiGLU, rather than a Wan GELU.
    """

    targets = (('self_attn', 'q_proj'), ('self_attn', 'k_proj'),
               ('self_attn', 'v_proj'), ('self_attn', 'o_proj'),
               ('mlp', 'up_proj'), ('mlp', 'down_proj'))

    def __init__(self, text_model, *, sites=(0, 7, 14, 21, 28),
                 tail_layers=8, rank=32, alpha=32, checkpointing=True):
        super().__init__()
        self.sites = tuple(int(s) for s in sites)
        if not self.sites or len(set(self.sites)) != len(self.sites):
            raise ValueError('Every physical depth must have its own adapter bank')
        if not 1 <= tail_layers < len(text_model.layers):
            raise ValueError('Retain a frozen prefix and nonempty pretrained tail')
        if (getattr(text_model.config, 'attention_dropout', 0.) != 0.
                or any(isinstance(m, nn.Dropout) and m.p != 0.
                       for m in text_model.modules())):
            raise ValueError('This module does not alter foundation dropout')
        if getattr(text_model, 'is_gradient_checkpointing', False):
            raise ValueError('Use a fresh foundation; tail checkpointing is explicit')
        self.foundation = text_model.eval().requires_grad_(False)
        self.prefix_layers = len(text_model.layers)-tail_layers
        self.width = int(text_model.config.hidden_size)
        self.checkpointing = bool(checkpointing)
        source_tail = tuple(text_model.layers[self.prefix_layers:])

        def private_tail(*, learned):
            # deepcopy copies the module structure. The memo preserves only
            # immutable parameter storage; adapters are added AFTER this copy.
            memo = {id(p): p for p in self.foundation.parameters()}
            result = nn.ModuleList(copy.deepcopy(layer, memo) for layer in source_tail)
            for layer in result:
                layer.gradient_checkpointing = False
                for group, name in self.targets:
                    owner = getattr(layer, group)
                    base = getattr(owner, name)
                    wrapped = (PhysicalLanguageAdapter(base, rank, alpha)
                               if learned else FrozenProjection(base))
                    setattr(owner, name, wrapped)
                # Preserve the frozen SwiGLU gate but return its native product
                # in FP32 as well. The whole tail can then disable autocast;
                # SDPA must not silently cast adapted Q/K/V back to BF16.
                layer.mlp.gate_proj = FrozenProjection(layer.mlp.gate_proj)
            return result

        self.tails = nn.ModuleList(private_tail(learned=True) for _ in self.sites)
        # Only for an inference ablation. No reference prediction is added to
        # training, subtracted from the source, or treated as a teacher target.
        self.frozen_tail = private_tail(learned=False)
        self._validate_ownership()

    def _validate_ownership(self):
        if any(p.requires_grad for p in self.foundation.parameters()):
            raise ValueError('An original Qwen parameter was made trainable')
        seen = set()
        for tail in self.tails:
            learned = [p for p in tail.parameters() if p.requires_grad]
            if not learned or any(p.dtype != torch.float32 for p in learned):
                raise ValueError('Private adapters need real FP32 trainable storage')
            if any(id(p) in seen for p in learned):
                raise ValueError('Different depths must not share learned adapters')
            seen.update(id(p) for p in learned)

    def train(self, mode=True):
        super().train(mode)
        self.foundation.eval()
        self.frozen_tail.eval()
        return self

    def _tail(self, layers, hidden, *, mask, text_positions, rotary, cache_position):
        with torch.autocast(hidden.device.type, enabled=False):
            for layer in layers:
                kwargs = dict(attention_mask=mask, position_ids=text_positions,
                              position_embeddings=rotary, cache_position=cache_position,
                              use_cache=False, past_key_values=None)
                if self.training and self.checkpointing and torch.is_grad_enabled():
                    # The concrete layer is a callable argument captured NOW. No
                    # loop-variable closure or globally selected adapter at backward.
                    hidden = checkpoint(layer, hidden, use_reentrant=False,
                                        preserve_rng_state=False, **kwargs)
                else:
                    hidden = layer(hidden, **kwargs)
            return self.foundation.norm(hidden.float()).float()

    def forward(self, input_ids, word_indices, *, adapters_enabled=True):
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
            raise ValueError('Use one complete, unpadded reasoning sequence')
        if (word_indices.ndim != 1 or word_indices.numel() == 0
                or word_indices.dtype != torch.long):
            raise ValueError('Every original source word needs a subtoken mapping')
        if (bool((word_indices < 0).any())
                or bool((word_indices >= input_ids.shape[1]).any())
                or bool((word_indices[1:] < word_indices[:-1]).any())):
            raise ValueError('Use ordered actual source-token indices')
        if not adapters_enabled and (self.training or torch.is_grad_enabled()):
            raise ValueError('The disabled-adapter reference is an inference control only')
        embedding = self.foundation.get_input_embeddings()
        if input_ids.device != embedding.weight.device or word_indices.device != input_ids.device:
            raise ValueError('Tokens, word mapping and the foundation must share a device')
        length = input_ids.shape[1]
        text_positions = torch.arange(length, device=input_ids.device)[None]
        positions = text_positions[None].expand(3, -1, -1)
        # FP32 additive mask works with the BF16 prefix and FP32 adapted QKV.
        mask = torch.zeros(length, length, device=input_ids.device, dtype=torch.float32)
        mask.masked_fill_(torch.ones_like(mask, dtype=torch.bool).triu(1), float('-inf'))
        mask = mask[None, None]
        cache_position = text_positions[0]
        autocast = dict(device_type=input_ids.device.type, dtype=torch.bfloat16,
                        enabled=embedding.weight.dtype == torch.bfloat16)
        with torch.autocast(**autocast):
            with torch.no_grad():
                hidden = embedding(input_ids)
                rotary = self.foundation.rotary_emb(hidden, positions)
                for layer in self.foundation.layers[:self.prefix_layers]:
                    hidden = layer(hidden, attention_mask=mask, position_ids=text_positions,
                        position_embeddings=rotary, cache_position=cache_position,
                        use_cache=False, past_key_values=None)
            hidden = hidden.detach().float()
            if not adapters_enabled:
                source = self._tail(self.frozen_tail, hidden, mask=mask,
                    text_positions=text_positions, rotary=rotary, cache_position=cache_position)
                words = source[:, word_indices]
                return tuple(words for _ in self.sites)
            result = []
            for tail in self.tails:
                source = self._tail(tail, hidden, mask=mask, text_positions=text_positions,
                                    rotary=rotary, cache_position=cache_position)
                result.append(source[:, word_indices])
        return tuple(result)


class ReasoningTokenizer:
    """Unchanged complete reasoning, exactly mapped to the existing source rows."""

    def __init__(self, tokenizer, *, device='cuda'):
        self.tokenizer, self.device = tokenizer, device

    def __call__(self, evidence):
        relations = evidence['relations']
        if (not relations or not all(isinstance(line, str) and line.strip()
                                     for line in relations)):
            raise ValueError('Joint-null is handled by the caller; do not encode an empty source')
        text = '\n'.join(relations)
        spans = tuple(re.finditer(r'\S+', text))
        if [match.group() for match in spans] != evidence['word_strings']:
            raise ValueError('Complete reasoning text and native source-word rows differ')
        encoded = self.tokenizer(text, add_special_tokens=False, truncation=False,
                                 return_offsets_mapping=True, return_tensors='pt')
        offsets = encoded['offset_mapping'][0]
        word_indices = []
        for match in spans:
            overlap = (offsets[:, 1] > match.start()) & (offsets[:, 0] < match.end())
            count = int(overlap.sum())
            if count == 0:
                raise ValueError('A reasoning word was lost during tokenization')
            # Qwen is a decoder: the last piece has seen the complete word.
            # Earlier pieces need not have its full lexical meaning yet.
            word_indices.append(int(overlap.nonzero().flatten()[-1]))
        return encoded['input_ids'].to(self.device), torch.tensor(
            word_indices, dtype=torch.long, device=self.device)
