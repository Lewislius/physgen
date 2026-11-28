"""Frozen Qwen reads the target request and the complete reasoning.

Only actual reasoning-word rows become word values. One shared bank of MQ
input embeddings is learned through the frozen language model. No Qwen LoRA,
language weight updates, generated text or preprocessing-cache writes.
"""
from dataclasses import dataclass
import math
import re

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


SOURCE_SCHEMA = 'R20IT9-frozen-Qwen-shared64-online-reasoning-v1'
READING_INSTRUCTION = (
    'Read the request and its proposed physical explanation. Preserve the stated '
    'conditions, negation, interactions, and outcomes. Distinguish stated facts '
    'from assumptions; an unsupported necessity claim is not a physical law.')


@dataclass(frozen=True)
class ReasoningTokens:
    input_ids: torch.Tensor
    word_indices: torch.Tensor
    chat_template: str
    reading_instruction: str
    target_request: str
    presentation_seconds: float
    reasoning: str


class ReasoningTokenizer:
    def __init__(self, tokenizer, *, device='cuda', reading_instruction=READING_INSTRUCTION):
        self.tokenizer, self.device = tokenizer, device
        self.reading_instruction = reading_instruction
        self.chat_template = tokenizer.chat_template
        if not isinstance(self.chat_template, str) or not self.chat_template:
            raise ValueError('Use the existing official Qwen chat template')

    def __call__(self, evidence, *, target_request, presentation_seconds):
        if not isinstance(target_request, str):
            raise TypeError('Pass the current target request explicitly, also during an R swap')
        if not math.isfinite(presentation_seconds) or presentation_seconds <= 0:
            raise ValueError('Use the actual target presentation interval')
        lines = evidence['relations']
        if not lines or not all(isinstance(line, str) and line.strip() for line in lines):
            raise ValueError('The caller skips the physical path for a joint-null example')
        body = '\n'.join(lines)
        spans = tuple(re.finditer(r'\S+', body))
        if [match.group() for match in spans] != evidence['word_strings']:
            raise ValueError('Complete reasoning and native word identities differ')
        header = (f'Request: {target_request}\n'
                  f'Presentation interval: {presentation_seconds:.6f} seconds.\n'
                  'Proposed physical explanation:\n')
        messages = [dict(role='system', content=self.reading_instruction),
                    dict(role='user', content=header + body)]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False,
                                                  add_generation_prompt=True)
        boundary = '\x00'
        if boundary in header or boundary in body or boundary in self.reading_instruction:
            raise ValueError('The string-only boundary probe occurs in input text')
        probe = self.tokenizer.apply_chat_template(
            [messages[0], dict(role='user', content=boundary)],
            tokenize=False, add_generation_prompt=True)
        if probe.count(boundary) != 1:
            raise ValueError('The official template must preserve one complete user body')
        prefix, _, suffix = probe.partition(boundary)
        if text != prefix + header + body + suffix:
            raise ValueError('The template modified the complete source')
        start = len(prefix) + len(header)
        encoded = self.tokenizer(text, add_special_tokens=False, truncation=False,
                                 return_offsets_mapping=True, return_tensors='pt')
        offsets = encoded['offset_mapping'][0]
        word_indices = []
        for span in spans:
            overlap = ((offsets[:, 1] > start + span.start())
                       & (offsets[:, 0] < start + span.end()))
            if not bool(overlap.any()):
                raise ValueError('Tokenization lost an original reasoning word')
            word_indices.append(int(overlap.nonzero().flatten()[-1]))
        return ReasoningTokens(encoded['input_ids'].to(self.device),
            torch.tensor(word_indices, dtype=torch.long, device=self.device),
            self.chat_template, self.reading_instruction, target_request,
            float(presentation_seconds), body)


class PhysicalInformationExtraction(nn.Module):
    def __init__(self, text_model, *, chat_template, queries=64,
                 reading_instruction=READING_INSTRUCTION, checkpointing=True):
        super().__init__()
        if queries < 1:
            raise ValueError('Use a nonempty shared MQ bank')
        if getattr(text_model.config, 'attention_dropout', 0.) != 0.:
            raise ValueError('The frozen source must retain its original zero-dropout policy')
        self.foundation = text_model.requires_grad_(False).eval()
        self.width = text_model.config.hidden_size
        self.chat_template = chat_template
        self.reading_instruction = reading_instruction
        self.checkpointing = bool(checkpointing)
        self.queries = nn.Parameter(torch.empty(queries, self.width,
            device=text_model.get_input_embeddings().weight.device, dtype=torch.float32))
        nn.init.normal_(self.queries, std=text_model.config.initializer_range)

    def train(self, mode=True):
        super().train(mode)
        self.foundation.eval()
        return self

    def source_recipe(self):
        return dict(schema=SOURCE_SCHEMA, queries=self.queries.shape[0], width=self.width,
            chat_template=self.chat_template, reading_instruction=self.reading_instruction,
            qwen_parameter_updates=False, qwen_lora=False,
            values='actual reasoning word rows only', context='current target request',
            query_values=False)

    def forward(self, tokens):
        if not isinstance(tokens, ReasoningTokens):
            raise TypeError('Use complete reasoning with an explicit original-word mapping')
        if (tokens.chat_template != self.chat_template
                or tokens.reading_instruction != self.reading_instruction):
            raise ValueError('Source input recipe differs from the checkpointed recipe')
        ids, indices = tokens.input_ids, tokens.word_indices
        if (ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] == 0
                or indices.ndim != 1 or indices.numel() == 0
                or indices.dtype != torch.long
                or bool((indices < 0).any()) or bool((indices >= ids.shape[1]).any())
                or bool((indices[1:] < indices[:-1]).any())):
            raise ValueError('Use every corresponding original reasoning word')
        with torch.no_grad():
            prefix = self.foundation.get_input_embeddings()(ids)
        query = self.queries.to(prefix.dtype)[None]
        combined = torch.cat((prefix, query), dim=1)
        size = combined.shape[1]
        allowed = torch.ones(size, size, dtype=torch.bool, device=combined.device).tril()
        mask = combined.new_zeros(1, 1, size, size).masked_fill(~allowed, float('-inf'))
        positions = torch.arange(size, device=combined.device)[None]

        def execute(features, attention_mask, position_ids):
            return self.foundation(inputs_embeds=features, attention_mask=attention_mask,
                position_ids=position_ids, use_cache=False, return_dict=True).last_hidden_state

        # Only MQ input embeddings are learned. Keeping autograd here is
        # necessary for them; it never enables a gradient for Qwen parameters.
        out = (checkpoint(execute, combined, mask, positions, use_reentrant=False)
               if self.checkpointing and self.training and torch.is_grad_enabled()
               else execute(combined, mask, positions))
        return out[:, indices].detach().float(), out[:, ids.shape[1]:].float()
