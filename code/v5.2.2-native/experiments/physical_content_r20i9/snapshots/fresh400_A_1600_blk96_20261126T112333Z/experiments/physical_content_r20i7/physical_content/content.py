"""Reasoning-token execution values and native-addressed source keys.

Caption informs the native video state and hence the physical query. It is not
an alternative value source in the physical memory: otherwise enhancement can
replace a swapped reasoning with the unchanged target request. The two rounds
themselves are inherited machinery, not a novelty of this revision.

Existing Qwen reasoning tokens were encoded with their request as context.
That contextualization is intentional; selecting reasoning rows is not a claim
that their hidden states contain no request information.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .source_response import SourceKV


def normalize(x):
    return F.layer_norm(x.float(), (x.shape[-1],))


class WordEnhancement(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        if width % heads:
            raise ValueError('Source width must divide into heads')
        self.heads = heads
        self.q, self.k, self.v, self.o = (
            nn.Linear(width, width, bias=False) for _ in range(4))
        self.ffn = nn.Sequential(nn.Linear(width, 2*width, bias=False), nn.GELU(),
                                 nn.Linear(2*width, width, bias=False))

    def forward(self, words, context):
        def split(x):
            return x.unflatten(-1, (self.heads, x.shape[-1]//self.heads)).transpose(1, 2)
        query, context = normalize(words), normalize(context)
        values = F.scaled_dot_product_attention(split(self.q(query)), split(self.k(context)),
                                                split(self.v(context)))
        words = words + self.o(values.transpose(1, 2).flatten(2))
        return words + self.ffn(normalize(words))


class SourceMemory(nn.Module):
    def __init__(self, qwen_width, width, heads, interface, sites=1):
        super().__init__()
        self.register_buffer('mean', interface['mean'].detach().float().clone())
        self.register_buffer('scale', interface['scale'].detach().float().clone())
        if self.mean.numel() != qwen_width or self.scale.numel() not in (1, qwen_width):
            raise ValueError('Use the existing source normalization interface')
        if not bool(torch.isfinite(self.scale).all()) or not bool((self.scale > 0).all()):
            raise ValueError('Invalid cached feature scales')
        self.blocks = nn.ModuleList([WordEnhancement(qwen_width, heads) for _ in range(2)])
        self.kv = SourceKV(qwen_width, width, sites)

    def source_target(self, evidence):
        # The target precedes every learned enhancement/projection, so it
        # cannot collapse jointly with the reader. Retain each contextual word.
        words = (evidence['words'].detach().float()-self.mean)/self.scale
        return normalize(words[None] if words.ndim == 2 else words).detach()

    def forward(self, evidence, *, qwen_value=True):
        if not any(str(s).strip() for s in evidence['relations']):
            return None
        # The short reasoning sequence is small relative to video tokens.
        # Keep its enhancement in FP32 as well as its K/V bridge: casting only
        # the bridge cannot undo rounding jumps introduced upstream by AMP.
        with torch.autocast(evidence['words'].device.type, enabled=False):
            words = (evidence['words'].detach().float()-self.mean)/self.scale
            native = evidence['native_condition'].detach().float()
            if words.ndim == 2:
                words, native = words[None], native[None]
            if words.shape[:2] != native.shape[:2] or words.shape[1] == 0:
                raise ValueError('One enhanced row and native value per complete source word')
            context = words
            enhanced = words
            for block in self.blocks:
                enhanced = block(enhanced, context)
            keys, values = self.kv(normalize(enhanced), native)
        return keys, values if qwen_value else tuple(torch.zeros_like(value) for value in values)


def matched_evidence(evidence, words, native):
    """Assemble existing caches without allowing a same-length source mixup."""
    sample = evidence['sample']
    if native.get('sample') != sample or ('sample' in words and words['sample'] != sample):
        raise ValueError('Source caches belong to different samples')
    if any(record.get('scope') != 'request_only' for record in (evidence, native)):
        raise ValueError('Only request-only evidence is supported')
    if 'scope' in words and words['scope'] != 'request_only':
        raise ValueError('Source word scope disagrees with request-only evidence')
    if 'sample' not in words:
        # Existing 1600-cache word files omit metadata. Their full word tensors
        # are also embedded in the identified request cache: verify that actual
        # correspondence rather than invent metadata or regenerate the cache.
        for name in ('words','word_positions','word_groups'):
            if name not in evidence or not torch.equal(words[name],evidence[name]):
                raise ValueError('Legacy source words do not match the identified request')
    labels = words['word_strings']
    if labels != native['word_strings']:
        raise ValueError('Qwen and native rows refer to different words')
    if 'word_strings' in evidence and labels != evidence['word_strings']:
        raise ValueError('Reasoning source and source-word features disagree')
    if len(labels) != words['words'].shape[0] or len(labels) != native['native_words'].shape[0]:
        raise ValueError('Source-row count differs from word identities')
    if 'relations' in words and words['relations'] != evidence['relations']:
        raise ValueError('Different reasoning text under the same sample ID')
    return dict(evidence, words=words['words'], native_condition=native['native_words'],
                word_positions=words['word_positions'], word_groups=words['word_groups'],
                word_strings=labels)


