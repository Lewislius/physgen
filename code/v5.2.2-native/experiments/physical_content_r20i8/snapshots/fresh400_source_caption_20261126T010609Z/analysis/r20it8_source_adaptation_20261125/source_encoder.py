"""Provisional physical extraction module; not a submitted IT8 architecture.

One frozen Qwen language prefix, private late-layer adapters at each Wan site,
and every original reasoning word retained. No image input, request value row,
query slots, generated text, teacher target, or feature-cache preprocessing.

Frozen base storage can be shared without sharing a learned parameter. No
mutable adapter selector is used during checkpoint recomputation. The neutral
Wan interface and the final fusion module are deliberately outside this file.
"""
import copy
from dataclasses import dataclass
import math
import re

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


READING_INSTRUCTION = (
    'Read this proposed physical explanation as context. Relate its stated '
    'conditions and interactions to observable changes; distinguish a demonstrated '
    'dependency from an incidental scene attribute or an unsupported claim of necessity. '
    'Preserve each claim\'s negation and conditions, whether an outcome is asserted, '
    'prevented, or only possible, and any stated reversible or irreversible change; '
    'do not add unstated outcomes.'
)
SOURCE_SCHEMA = 'R20-full-context-source-word-queries-chat-v2'
PROMPT_FORMAT = 'official system/user chat plus assistant readout prefix'


@dataclass(frozen=True)
class ReasoningTokens:
    input_ids: torch.Tensor
    word_indices: torch.Tensor
    reasoning_mask: torch.Tensor
    reading_instruction: str
    chat_template: str
    reasoning_text: str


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

    def __init__(self, text_model, *, chat_template, sites=(0, 7, 14, 21, 28),
                 tail_layers=8, rank=32, alpha=32, checkpointing=True,
                 reading_instruction=READING_INSTRUCTION):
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
        if text_model.config._attn_implementation not in ('sdpa', 'eager'):
            raise ValueError('Full source-query masks require explicit SDPA/eager attention')
        if not isinstance(reading_instruction, str):
            raise TypeError('The fixed physical reading instruction is part of the model recipe')
        if not isinstance(chat_template, str) or not chat_template:
            raise ValueError('Persist the exact local official tokenizer chat template')
        self.foundation = text_model.eval().requires_grad_(False)
        self.prefix_layers = len(text_model.layers)-tail_layers
        self.width = int(text_model.config.hidden_size)
        self.checkpointing = bool(checkpointing)
        self.reading_instruction = reading_instruction
        self.chat_template = chat_template
        self.rank, self.alpha = int(rank), float(alpha)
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
        self.learned_names = tuple(name for name, parameter in self.named_parameters()
                                   if parameter.requires_grad)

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

    @property
    def source_recipe(self):
        """Exact interpretation of the learned source parameters."""
        return dict(schema=SOURCE_SCHEMA, reading_instruction=self.reading_instruction,
            prompt_format=PROMPT_FORMAT, chat_template=self.chat_template,
            sites=list(self.sites), prefix_layers=self.prefix_layers,
            tail_layers=len(self.tails[0]), rank=self.rank, alpha=self.alpha,
            word_features='last-subtoken h_prefix, full-source tail queries',
            query_positions='after complete prefix',
            query_reads='reasoning body only; no instruction/query rows',
            qkv_and_residual_precision='FP32')

    def learned_checkpoint(self):
        """Export private adapters with the source format they were trained on.

        The foundation is loaded from the existing official model separately;
        it must not be copied into five supposedly independent learned banks.
        """
        parameters = dict(self.named_parameters())
        return dict(source_recipe=copy.deepcopy(self.source_recipe), parameters={
            name: parameters[name].detach().cpu().clone() for name in self.learned_names})

    def load_learned_checkpoint(self, state):
        """Validate the complete recipe and all tensors before changing state."""
        if not isinstance(state, dict) or set(state) != {'source_recipe', 'parameters'}:
            raise ValueError('Source adapters require their complete learned checkpoint')
        if state['source_recipe'] != self.source_recipe:
            raise ValueError('Source checkpoint and current interpretation differ')
        parameters = dict(self.named_parameters())
        expected = {name: parameters[name] for name in self.learned_names}
        saved = state['parameters']
        if not isinstance(saved, dict) or set(saved) != set(expected):
            raise ValueError('Every private source adapter must be restored exactly once')
        for name, parameter in expected.items():
            tensor = saved[name]
            if (not isinstance(tensor, torch.Tensor) or tensor.shape != parameter.shape
                    or tensor.dtype != torch.float32 or not bool(torch.isfinite(tensor).all())):
                raise ValueError(f'Invalid private source parameter: {name}')
        with torch.no_grad():
            for name, parameter in expected.items():
                parameter.copy_(saved[name])

    @staticmethod
    def source_query_mask(reasoning_mask, count):
        """Native causal prefix; independent word queries read all source text.

        A query can read its original source token, but not its duplicated
        query row. This avoids counting the same initial key/value twice.
        Text instruction rows remain contextual inputs to the original R;
        queries have no direct attention to those common instruction rows.
        """
        length = reasoning_mask.numel()
        allowed = torch.zeros(length+count, length+count,
                              dtype=torch.bool, device=reasoning_mask.device)
        allowed[:length, :length] = torch.ones(length, length,
            dtype=torch.bool, device=reasoning_mask.device).tril()
        allowed[length:, :length] = reasoning_mask[None]
        mask = torch.zeros_like(allowed, dtype=torch.float32)
        return mask.masked_fill(~allowed, float('-inf'))[None, None]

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

    def forward(self, tokens, *, adapters_enabled=True, reading_instruction_enabled=True):
        if not isinstance(tokens, ReasoningTokens):
            raise TypeError('Use complete reasoning tokens and an explicit source-word mapping')
        if not isinstance(tokens.reasoning_text, str) or not tokens.reasoning_text.strip():
            raise ValueError('Source tokens must retain their actual reasoning text')
        if tokens.chat_template != self.chat_template:
            raise ValueError('Tokenizer chat template and checkpoint source recipe differ')
        if not reading_instruction_enabled and (self.training or torch.is_grad_enabled()):
            raise ValueError('Removing the reading instruction is an explicit inference control only')
        expected_instruction = self.reading_instruction if reading_instruction_enabled else ''
        if tokens.reading_instruction != expected_instruction:
            raise ValueError('Tokenizer instruction and checkpoint source recipe differ')
        input_ids, word_indices, reasoning_mask = (tokens.input_ids,
            tokens.word_indices, tokens.reasoning_mask)
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
            raise ValueError('Use one complete, unpadded reasoning sequence')
        if (word_indices.ndim != 1 or word_indices.numel() == 0
                or word_indices.dtype != torch.long):
            raise ValueError('Every original source word needs a subtoken mapping')
        if (bool((word_indices < 0).any())
                or bool((word_indices >= input_ids.shape[1]).any())
                or bool((word_indices[1:] < word_indices[:-1]).any())):
            raise ValueError('Use ordered actual source-token indices')
        if (reasoning_mask.shape != (input_ids.shape[1],)
                or reasoning_mask.dtype != torch.bool
                or not bool(reasoning_mask.any())):
            raise ValueError('A nonempty reasoning body must be distinguished from its instruction')
        if not adapters_enabled and (self.training or torch.is_grad_enabled()):
            raise ValueError('The disabled-adapter reference is an inference control only')
        embedding = self.foundation.get_input_embeddings()
        if (input_ids.device != embedding.weight.device
                or word_indices.device != input_ids.device
                or reasoning_mask.device != input_ids.device):
            raise ValueError('Tokens, word mapping and the foundation must share a device')
        if not bool(reasoning_mask[word_indices].all()):
            raise ValueError('Every query must come from an actual reasoning word')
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
            # Original words, already at the native prefix-layer hidden scale,
            # become content-bearing readout queries. No learnable query bank.
            hidden = torch.cat((hidden, hidden[:, word_indices]), dim=1)
            count = word_indices.numel()
            tail_positions = torch.arange(length+count, device=input_ids.device)[None]
            tail_rotary = self.foundation.rotary_emb(
                hidden, tail_positions[None].expand(3, -1, -1))
            # Queries are post-R readouts. Their positions have nonnegative
            # query-key distances to R, as in the pretrained causal decoder.
            # Reusing original earlier positions would introduce unseen
            # negative distances; an explicit mask alone would not repair it.
            tail_mask = self.source_query_mask(reasoning_mask, count)
            tail_cache_position = tail_positions[0]
            if not adapters_enabled:
                source = self._tail(self.frozen_tail, hidden, mask=tail_mask,
                    text_positions=tail_positions, rotary=tail_rotary,
                    cache_position=tail_cache_position)
                words = source[:, -count:]
                return tuple(words for _ in self.sites)
            result = []
            for tail in self.tails:
                source = self._tail(tail, hidden, mask=tail_mask,
                    text_positions=tail_positions, rotary=tail_rotary,
                    cache_position=tail_cache_position)
                result.append(source[:, -count:])
        return tuple(result)


class ReasoningTokenizer:
    """Unchanged complete reasoning, exactly mapped to the existing source rows."""

    def __init__(self, tokenizer, *, device='cuda', reading_instruction=READING_INSTRUCTION):
        if not isinstance(reading_instruction, str):
            raise TypeError('Use the saved physical reading instruction verbatim')
        self.tokenizer, self.device = tokenizer, device
        self.reading_instruction = reading_instruction
        self.chat_template = tokenizer.chat_template
        if not isinstance(self.chat_template, str) or not self.chat_template:
            raise ValueError('Use the existing official Qwen tokenizer chat template')

    def __call__(self, evidence):
        relations = evidence['relations']
        if (not relations or not all(isinstance(line, str) and line.strip()
                                     for line in relations)):
            raise ValueError('Joint-null is handled by the caller; do not encode an empty source')
        body = '\n'.join(relations)
        spans = tuple(re.finditer(r'\S+', body))
        if [match.group() for match in spans] != evidence['word_strings']:
            raise ValueError('Complete reasoning text and native source-word rows differ')
        if self.tokenizer.chat_template != self.chat_template:
            raise ValueError('The tokenizer chat template changed after initialization')
        messages = [dict(role='system', content=self.reading_instruction),
                    dict(role='user', content=body)]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False,
                                                  add_generation_prompt=True)
        # Render a string-only boundary probe, never an encoded/model input.
        # This locates the user text exactly even if its words also occur in
        # the instruction. It also rejects templates that alter source text.
        boundary = '\x00'
        if boundary in self.reading_instruction or boundary in body:
            raise ValueError('The text-boundary probe must not occur in source content')
        probe = self.tokenizer.apply_chat_template(
            [messages[0], dict(role='user', content=boundary)],
            tokenize=False, add_generation_prompt=True)
        if probe.count(boundary) != 1:
            raise ValueError('The chat template does not preserve a unique user body')
        header, _, footer = probe.partition(boundary)
        if text != header+body+footer:
            raise ValueError('The chat template changed the complete reasoning body')
        body_start, body_end = len(header), len(header)+len(body)
        encoded = self.tokenizer(text, add_special_tokens=False, truncation=False,
                                 return_offsets_mapping=True, return_tensors='pt')
        offsets = encoded['offset_mapping'][0]
        word_indices = []
        for match in spans:
            overlap = ((offsets[:, 1] > body_start+match.start())
                       & (offsets[:, 0] < body_start+match.end()))
            count = int(overlap.sum())
            if count == 0:
                raise ValueError('A reasoning word was lost during tokenization')
            # Qwen is a decoder: the last piece has seen the complete word.
            # Earlier pieces need not have its full lexical meaning yet.
            word_indices.append(int(overlap.nonzero().flatten()[-1]))
        reasoning_mask = (offsets[:, 1] > body_start) & (offsets[:, 0] < body_end)
        return ReasoningTokens(encoded['input_ids'].to(self.device),
            torch.tensor(word_indices, dtype=torch.long, device=self.device),
            reasoning_mask.to(self.device), self.reading_instruction, self.chat_template, body)
