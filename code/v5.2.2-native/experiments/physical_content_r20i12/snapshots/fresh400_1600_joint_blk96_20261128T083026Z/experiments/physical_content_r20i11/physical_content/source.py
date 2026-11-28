"""A copied Qwen decoder receives its real input, not final-normalized words.

Original Qwen is immutable. The entire original explanation remains in the
copied decoder context; the native-word mapping only selects its output rows.
No MQ, request-valued memory, or generated text is introduced.
"""
import copy
from dataclasses import dataclass
import re

import torch
from torch import nn


@dataclass(frozen=True)
class ReasoningTokens:
    input_ids: torch.Tensor
    text_indices: torch.Tensor
    word_indices: torch.Tensor
    reasoning: str
    template: str


class ReasoningTokenizer:
    def __init__(self, tokenizer, device='cuda'):
        self.tokenizer, self.device = tokenizer, device
        self.template = tokenizer.chat_template
        if not isinstance(self.template, str) or not self.template:
            raise ValueError('Use the official local Qwen tokenizer')

    def __call__(self, evidence):
        reasoning = '\n'.join(evidence['relations'])
        if not reasoning.strip():
            raise ValueError('Absent conditions skip the physical source')
        if 'word_strings' in evidence and evidence['word_strings'] != reasoning.split():
            raise ValueError('Complete reasoning and native words disagree')
        marker = '\x00'
        if marker in reasoning:
            raise ValueError('Unexpected source boundary marker')
        apply = lambda body: self.tokenizer.apply_chat_template(
            [dict(role='user', content=body)], tokenize=False, add_generation_prompt=True)
        before, separator, after = apply(marker).partition(marker)
        text = apply(reasoning)
        if not separator or text != before + reasoning + after:
            raise ValueError('The source template modified the original explanation')
        encoded = self.tokenizer(text, add_special_tokens=False, truncation=False,
                                 return_offsets_mapping=True, return_tensors='pt')
        offsets = encoded['offset_mapping'][0]
        begin, end = len(before), len(before) + len(reasoning)
        indices = ((offsets[:, 1] > begin) & (offsets[:, 0] < end)).nonzero().flatten()
        words = []
        for match in re.finditer(r'\S+', reasoning):
            overlap = ((offsets[:, 1] > begin + match.start()) &
                       (offsets[:, 0] < begin + match.end())).nonzero().flatten()
            if not len(overlap):
                raise ValueError('An original source word lost its token mapping')
            words.append(overlap[-1])
        return ReasoningTokens(encoded['input_ids'].to(self.device),
            indices.to(self.device), torch.stack(words).to(self.device), reasoning, self.template)


class CompleteReasoningEnhancement(nn.Module):
    def __init__(self, foundation, template):
        super().__init__()
        self.foundation = foundation.eval().requires_grad_(False)
        self.enhancement = copy.deepcopy(foundation.layers[-1]).float().requires_grad_(True)
        self.output_norm = copy.deepcopy(foundation.norm).float().requires_grad_(True)
        self.template = template
        self.width = foundation.config.hidden_size
        self.source_depth = len(foundation.layers) - 1
        if getattr(foundation.config, 'attention_dropout', 0.) != 0.:
            raise ValueError('This source uses deterministic official text layers')

    def train(self, mode=True):
        super().train(mode)
        self.foundation.eval()
        return self

    def forward(self, tokens):
        if not isinstance(tokens, ReasoningTokens) or tokens.template != self.template:
            raise ValueError('Use the matching complete-source tokenizer')
        captured = {}

        def capture(module, args, kwargs):
            if captured:
                raise RuntimeError('The final source layer unexpectedly ran twice')
            captured.update(kwargs)
            if args:
                if len(args) != 1 or 'hidden_states' in captured:
                    raise ValueError('Unexpected official decoder calling convention')
                captured['hidden_states'] = args[0]

        hook = self.foundation.layers[-1].register_forward_pre_hook(capture, with_kwargs=True)
        try:
            with torch.no_grad():
                self.foundation(input_ids=tokens.input_ids, use_cache=False, return_dict=True)
        finally:
            hook.remove()
        hidden = captured.get('hidden_states')
        if hidden is None or hidden.shape[:2] != tokens.input_ids.shape:
            raise ValueError('Missing actual last-decoder input')
        if captured.get('past_key_values') is not None:
            raise ValueError('A physical source cannot reuse another request KV cache')
        # Text understanding is bidirectional within the complete explanation.
        # This is not a claim that language attention identifies physical causes.
        count = hidden.shape[1]
        mask = captured.get('attention_mask')
        if mask is None:
            allowed = torch.ones(count, count, dtype=torch.bool, device=hidden.device).tril()
            mask = hidden.new_zeros(1, 1, count, count).masked_fill(~allowed, float('-inf'))
        else:
            if not torch.is_tensor(mask) or mask.shape != (1, 1, count, count):
                raise ValueError('Use the original complete unpadded text sequence')
            mask = mask.clone()
        idx = tokens.text_indices
        mask[..., idx[:, None], idx[None, :]] = 0
        captured['attention_mask'] = mask.float()
        captured['hidden_states'] = hidden.float()
        with torch.autocast(hidden.device.type, enabled=False):
            output = self.enhancement(**captured)
            if isinstance(output, tuple):
                output = output[0]
            output = self.output_norm(output)
        return output[:, tokens.word_indices].float()
