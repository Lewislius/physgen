"""IT9-only correction of inputs to the copied Qwen physical modules.

Keep the evaluated dual64 extraction and all original contexts. Only physical
MQ states, complete physical text and its word addresses move to the actual
last-decoder input. The contextual bank keeps its existing normalized output.
The evaluated source and immutable A/B snapshots are not changed.
"""
from dataclasses import replace

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .dual_context import WholeReasoningExtraction, WholeReasoningInputs


class InputAlignedWholeReasoningExtraction(WholeReasoningExtraction):
    """Wrap existing IT9 parameters without reinitializing either MQ bank."""

    def __init__(self, original):
        nn.Module.__init__(self)
        if not isinstance(original, WholeReasoningExtraction):
            raise TypeError('Preserve the evaluated IT9 dual64 extraction')
        self.foundation = original.foundation
        self.width = original.width
        self.chat_template = original.chat_template
        self.checkpointing = original.checkpointing
        self.contextual_queries = original.contextual_queries
        self.physical_queries = original.physical_queries

    def _read(self, tokens, queries):
        # This view feeds newly learned cross-model query maps, rather than a
        # copy of the Qwen decoder. Retain its evaluated computation exactly.
        if tokens.role == 'request_context':
            return super()._read(tokens, queries)
        if tokens.role not in ('reasoning_only', 'physical_knowledge_only'):
            raise ValueError('Use a declared IT9 physical-text view')
        if (tokens.chat_template != self.chat_template
                or tokens.input_ids.ndim != 2 or tokens.input_ids.shape[0] != 1
                or tokens.input_ids.shape[1] == 0
                or tokens.text_memory_indices is None
                or tokens.text_memory_indices.numel() == 0
                or tokens.word_memory_indices is None
                or tokens.word_memory_indices.numel() == 0):
            raise ValueError('Keep the complete matching official source input')
        with torch.no_grad():
            prefix = self.foundation.get_input_embeddings()(tokens.input_ids)
        features = torch.cat((prefix, queries.to(prefix.dtype)[None]), dim=1)
        count = features.shape[1]
        allowed = torch.ones(count, count, device=features.device,
                             dtype=torch.bool).tril()
        attention = features.new_zeros(1, 1, count, count).masked_fill(
            ~allowed, float('-inf'))
        positions = torch.arange(count, device=features.device)[None]

        def execute(inputs, mask, coordinates):
            output = self.foundation(inputs_embeds=inputs, attention_mask=mask,
                position_ids=coordinates, use_cache=False,
                output_hidden_states=True, return_dict=True)
            hidden = output.hidden_states
            if (hidden is None or len(hidden) != len(self.foundation.layers) + 1
                    or hidden[-2].shape != inputs.shape):
                raise ValueError('Qwen did not expose its real final-decoder input')
            return hidden[-2]

        output = (checkpoint(execute, features, attention, positions,
                             use_reentrant=False)
                  if self.training and self.checkpointing and torch.is_grad_enabled()
                  else execute(features, attention, positions))
        # The causal prefix remains independent of future learned MQ inputs.
        # Keep it detached just as in IT9; MQ gradients still traverse Qwen.
        return (output[:, -queries.shape[0]:].float(),
                output[:, tokens.text_memory_indices].detach().float(),
                output[:, tokens.word_memory_indices].detach().float())

    def source_recipe(self):
        recipe = super().source_recipe()
        recipe.update(
            schema='R20IT9-dual64-copied-Qwen-input-aligned-v2',
            contextual_feature_location='original final-normalized Qwen output',
            physical_feature_location='actual last-decoder input, hidden_states[-2]',
            physical_word_address_location='same actual last-decoder input',
            foundation_parameter_updates=False,
            original_query_initialization_preserved=True)
        return recipe


class StatePhysicalExtraction(InputAlignedWholeReasoningExtraction):
    """Dual64 extraction, with full frozen law text and no law MQ summary."""

    def forward(self, inputs, *, physical_reasoning_intervention=False):
        if not isinstance(inputs, WholeReasoningInputs):
            raise TypeError('Use the actual separate contextual/R/law inputs')
        if physical_reasoning_intervention:
            if self.training or torch.is_grad_enabled():
                raise ValueError('Separating semantic and physical R is an inference intervention only')
            if (inputs.contextual.role != 'request_context'
                    or inputs.physical.role != 'reasoning_only'
                    or inputs.physical.request_context is not None):
                raise ValueError('The physical swap must retain the target semantic context')
            contextual, _, _ = self._read(inputs.contextual, self.contextual_queries)
            physical, memory, words = self._read(inputs.physical, self.physical_queries)
            result = dict(contextual=contextual, physical=physical,
                          physical_text_memory=memory, reasoning_word_memory=words)
        else:
            result = super().forward(replace(inputs, knowledge=None))
        if inputs.knowledge is not None:
            tokens = inputs.knowledge
            if (tokens.role != 'physical_knowledge_only'
                    or tokens.request_context is not None
                    or tokens.chat_template != self.chat_template
                    or tokens.text_memory_indices is None):
                raise ValueError('Keep the complete independent law text')
            with torch.no_grad():
                output = self.foundation(input_ids=tokens.input_ids,
                    use_cache=False, output_hidden_states=True, return_dict=True)
                hidden = output.hidden_states
                if hidden is None or len(hidden) != len(self.foundation.layers) + 1:
                    raise ValueError('The law view must expose the actual last-decoder input')
                result['knowledge_text_memory'] = hidden[-2][
                    :, tokens.text_memory_indices].detach().float()
        return result

    def source_recipe(self):
        recipe = super().source_recipe()
        recipe.update(schema='R20IT9.2-dual64-actual-Qwen-input-full-law-v1',
            knowledge_view='complete independent pre-final law text; no law MQ summary',
            physical_output='R-only physical64 plus complete original R memory')
        return recipe
