"""Apply enhanced physical content through the original caption representation.

Caption addressing remains native. The physical update uses the frozen
native text embedding's conditional response, then the same native V/O.
Only real caption tokens receive that update; padding never carries physics.
"""
import copy

import torch
from torch import nn
from torch.nn import functional as F


class SemanticPhysicsFusion(nn.Module):
    def __init__(self, native_block, text_embedding):
        super().__init__()
        attention = native_block.cross_attn
        self.width = native_block.dim
        self.heads = attention.num_heads
        # Caption tokens already live in the native text-key representation.
        # Do not initialize their query with a video-query distribution.
        self.caption_query = copy.deepcopy(attention.k).float().requires_grad_(True)
        self.caption_query_norm = copy.deepcopy(attention.norm_k).float().requires_grad_(True)
        first = text_embedding[0]
        if not isinstance(first, nn.Linear) or first.out_features != self.width:
            raise ValueError('Use the matching original native text projection')
        self.text_condition = nn.Linear(self.width, first.in_features, bias=False,
            device=attention.k.weight.device, dtype=torch.float32)
        with torch.no_grad():
            # This is a pretrained-coordinate backprojection initializer,
            # not claimed to be the inverse of the nonlinear text encoder.
            self.text_condition.weight.copy_(first.weight.detach().float().T)
        # The existing physical-content entry is the sole zero initializer.
        # Do not add another serial zero bridge that weakens initial learning.

    def _split(self, tensor):
        return tensor.unflatten(-1, (self.heads, self.width // self.heads)).transpose(1, 2)

    @staticmethod
    def native_text_response(text_embedding, caption, condition):
        """P(caption+condition)-P(caption), using the same frozen native P.

        Evaluate the GELU response before the final linear projection so no
        native output bias is repeated and small FP32 changes survive. This
        changes neither the original text encoder nor its caption keys.
        """
        if (len(text_embedding) != 3 or not isinstance(text_embedding[0], nn.Linear)
                or not isinstance(text_embedding[1], nn.GELU)
                or not isinstance(text_embedding[2], nn.Linear)):
            raise TypeError('Use the actual official Wan native text embedding')
        if any(parameter.requires_grad for parameter in text_embedding.parameters()):
            raise ValueError('The original native text embedding must remain frozen')
        first, activation, last = text_embedding
        bias = None if first.bias is None else first.bias.float()
        baseline = F.linear(caption.float(), first.weight.float(), bias)
        added = F.linear(condition.float(), first.weight.float(), None)
        response = activation(baseline + added) - activation(baseline)
        return F.linear(response, last.weight.float(), None)

    def forward(self, native, text_embedding, physical_reader, state,
                caption_context, caption_tokens, addresses, physical_content, native_words):
        frames, _, _ = addresses.shape
        caption_length = caption_tokens.shape[1]
        if (state.shape[0] != 1 or state.shape[1] % frames
                or caption_tokens.ndim != 3 or caption_tokens.shape[0] != 1
                or not 0 < caption_length <= caption_context.shape[1]):
            raise ValueError('Use the actual caption tokens and complete video grid')
        attention = native.cross_attn
        # Match the original caption query/key computation. This is a VALUE
        # response; native caption attention addresses are not rerouted.
        query = attention.norm_q(attention.q(native.norm3(state)))
        caption_keys = attention.norm_k(attention.k(caption_context))
        with torch.autocast(state.device.type, enabled=False):
            query_caption = self._split(self.caption_query_norm(self.caption_query(
                caption_context[:, :caption_length].float()))).expand(frames, -1, -1, -1)
            words = native_words.expand(frames, -1, -1)
            keys = self._split(physical_reader.norm_k(physical_reader.k(
                words.float() + physical_reader.key_update(addresses.float()))))
            values = self._split(physical_reader.execution_values(physical_content, words))
            # The two branches use the SAME enhanced physical memory at this
            # depth, with separate caption/video queries, not new free values.
            selected = F.scaled_dot_product_attention(query_caption, keys, values,
                dropout_p=0., is_causal=False).transpose(1, 2).flatten(2)
            read = physical_reader.o(selected)
            condition = self.text_condition(read)
            response = self.native_text_response(text_embedding,
                caption_tokens.expand(frames, -1, -1), condition)
            value_change = F.linear(response, attention.v.weight.float(), None)
            value_change = F.pad(value_change,
                (0, 0, 0, caption_context.shape[1] - caption_length))
            spatial = state.shape[1] // frames
            query = query.float().reshape(frames, spatial, self.heads,
                self.width // self.heads).transpose(1, 2)
            caption_keys = self._split(caption_keys.float()).expand(frames, -1, -1, -1)
            update = F.scaled_dot_product_attention(query, caption_keys,
                self._split(value_change), dropout_p=0., is_causal=False)
            update = update.transpose(1, 2).flatten(2).reshape_as(state)
            # The native O bias is already present in the original caption
            # result. Applying it again would create a source-free residual.
            return F.linear(update, attention.o.weight.float(), None)
