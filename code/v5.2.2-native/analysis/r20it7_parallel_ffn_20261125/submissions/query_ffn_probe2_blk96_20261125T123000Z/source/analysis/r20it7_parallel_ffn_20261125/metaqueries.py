"""Frozen-MLLM queries and source-linked reasoning enhancement, research only.

Unlike a resampler applied to cached final embeddings, the learnable queries
are INPUT embeddings to an actual frozen language transformer. Generation
gradients must cross that transformer to train them. No text is generated,
no teacher is trained, and this module never writes a preprocessing cache.

Only the query mechanism is borrowed from MetaQuery. The source-linked
connector and independent physical FFNs are this experiment's hypothesis;
they have no inherited VideoPhy2 or physical-causality guarantee.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


class FrozenMetaQueries(nn.Module):
    def __init__(self, text_model, *, sites=5, queries_per_site=16,
                 checkpointing=True):
        super().__init__()
        if sites < 1 or queries_per_site < 1:
            raise ValueError('Positive independent query-bank dimensions required')
        self.backbone = text_model.requires_grad_(False)
        if getattr(text_model.config, 'attention_dropout', 0.) != 0.:
            raise ValueError('Frozen-query checkpointing requires the existing zero-dropout model')
        if any(isinstance(m, nn.Dropout) and m.p != 0 for m in text_model.modules()):
            raise ValueError('This interface does not change the frozen model stochastic policy')
        self.width = text_model.config.hidden_size
        self.queries_per_site = int(queries_per_site)
        embedding = text_model.get_input_embeddings().weight
        self.queries = nn.ParameterList([
            nn.Parameter(torch.empty(queries_per_site, self.width,
                                     device=embedding.device, dtype=torch.float32))
            for _ in range(sites)])
        for bank in self.queries:
            nn.init.normal_(bank, std=text_model.config.initializer_range)
        self.checkpointing = bool(checkpointing)
        if self.checkpointing:
            self.backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={'use_reentrant': False})

    def train(self, mode=True):
        super().train(mode)
        # In HF the checkpointing path is enabled in training mode. The
        # pretrained model has no dropout or mutable running statistics;
        # weights remain frozen. eval/no_grad is used during ordinary sampling.
        self.backbone.train(bool(mode) and self.checkpointing)
        return self

    @staticmethod
    def mask_and_positions(prefix_length, groups, count, *, device, dtype):
        """One common frozen prefix; private causal query groups.

        A group's queries cannot read a different group's queries. Reusing
        the prefix computation does not share learned query parameters or
        create a depth-order interaction. Positions match separate forwards.
        This mask is token causality, not an assertion of physical causality.
        """
        total = prefix_length + groups*count
        allowed = torch.zeros(total, total, device=device, dtype=torch.bool)
        allowed[:prefix_length, :prefix_length] = torch.ones(
            prefix_length, prefix_length, device=device, dtype=torch.bool).tril()
        for group in range(groups):
            a = prefix_length + group*count
            allowed[a:a+count, :prefix_length] = True
            allowed[a:a+count, a:a+count] = torch.ones(
                count, count, device=device, dtype=torch.bool).tril()
        mask = torch.zeros(total, total, device=device, dtype=dtype)
        mask.masked_fill_(~allowed, float('-inf'))
        positions = torch.cat((torch.arange(prefix_length, device=device),
            torch.arange(prefix_length, prefix_length+count, device=device).repeat(groups)))
        return mask[None, None], positions[None]

    def forward(self, prefix_ids):
        if prefix_ids.ndim != 2 or prefix_ids.shape[0] != 1 or prefix_ids.shape[1] == 0:
            raise ValueError('One complete nonempty request/reasoning prefix is required')
        embedding = self.backbone.get_input_embeddings()
        if prefix_ids.device != embedding.weight.device:
            raise ValueError('Frozen MLLM and tokenized prefix must use the same device')
        with torch.no_grad():
            prefix = embedding(prefix_ids)
        # Do NOT put the backbone call under no_grad: the queries need its
        # input Jacobian even though every pretrained parameter is frozen.
        query = torch.cat(tuple(self.queries), dim=0).to(prefix.dtype)[None]
        combined = torch.cat((prefix, query), dim=1)
        mask, positions = self.mask_and_positions(prefix_ids.shape[1], len(self.queries),
            self.queries_per_site, device=prefix.device, dtype=prefix.dtype)
        out = self.backbone(inputs_embeds=combined, attention_mask=mask,
                            position_ids=positions, use_cache=False,
                            return_dict=True).last_hidden_state
        return tuple(part.float() for part in out[:, prefix_ids.shape[1]:].split(
            self.queries_per_site, dim=1))


class SourceRelationEnhancement(nn.Module):
    """Queries organize relationships; actual source words carry all values.

    Every input word retains its own residual row. Query states never become
    independent execution values, so a learned query residual cannot directly
    act as a source-independent appearance vector. Common source content can
    still be overused; that is not solved by an input-path contract alone.
    """
    def __init__(self, width=4096, heads=32):
        super().__init__()
        if width % heads:
            raise ValueError('Use the complete source width split across heads')
        self.width, self.heads = width, heads
        self.query_to_source = nn.Linear(width, width, bias=False)
        self.source_address = nn.Linear(width, width, bias=False)
        self.word_to_relation = nn.Linear(width, width, bias=False)
        self.relation_address = nn.Linear(width, width, bias=False)
        self.output = nn.Linear(width, width, bias=False)

    def _split(self, value):
        return value.unflatten(-1, (self.heads, self.width//self.heads)).transpose(1, 2)

    def forward(self, words, query_states):
        if words.ndim != 3 or query_states.ndim != 3:
            raise ValueError('Use batched complete source and query sequences')
        if words.shape[1] == 0 or query_states.shape[1] == 0:
            raise ValueError('This learned interface requires actual source words')
        with torch.autocast(words.device.type, enabled=False):
            words = words.float()
            w = F.layer_norm(words, (self.width,))
            q = F.layer_norm(query_states.float(), (self.width,))
            # The only values in both retrievals are the actual input words,
            # not query embeddings, current video states, or caption words.
            relation = F.scaled_dot_product_attention(
                self._split(self.query_to_source(q)),
                self._split(self.source_address(w)), self._split(words))
            relation = relation.transpose(1, 2).flatten(2)
            relation_key = F.layer_norm(relation, (self.width,))
            associated = F.scaled_dot_product_attention(
                self._split(self.word_to_relation(w)),
                self._split(self.relation_address(relation_key)), self._split(relation))
            associated = associated.transpose(1, 2).flatten(2)
            return words + self.output(associated)


def reasoning_prefix(evidence):
    """Unchanged cached text content; no rewritten or generated reasoning.

    Re-evaluating the prefix inside this trainable model is online model
    computation, not a claim that learned query outputs can be frozen into
    a one-time preprocessing cache. A query update changes those outputs.
    """
    relations = evidence['relations']
    if not any(str(s).strip() for s in relations):
        raise ValueError('Joint-null skips the entire query/physical path')
    # A whole-donor condition control includes the donor encoding context,
    # while the native target caption remains unchanged. Do not quietly use
    # target request here with donor-context cached word values.
    caption = evidence.get('reasoning_encoding_caption', evidence['caption'])
    duration = float(evidence.get('reasoning_encoding_duration', evidence['duration']))
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('Use the measured original presentation interval')
    header = (f'Request: {caption}\nPresentation interval: {duration:.3f} seconds.\n'
              'Conditional physical analysis:\n')
    return header + '\n'.join(f'[RELATION {i+1}] {s}' for i, s in enumerate(relations))
