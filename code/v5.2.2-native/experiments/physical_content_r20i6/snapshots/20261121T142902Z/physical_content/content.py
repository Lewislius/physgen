"""Full-source physical memory; Q enhances words rather than replacing them.

Wan-native encodings and Qwen encodings refer to the same complete reasoning
words. Learned queries organize the complete words/request, and each original
word retrieves that enhancement. The memory length is the source word length,
not the query count. Physical K and V project this same memory downstream.
"""
import torch
from torch import nn
from torch.nn import functional as F


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        if width % heads:
            raise ValueError('Attention width must divide into heads')
        self.heads = heads
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, width, bias=False)
        self.v = nn.Linear(width, width, bias=False)
        self.o = nn.Linear(width, width, bias=False)

    def forward(self, query, memory):
        def split(x):
            return x.unflatten(-1, (self.heads, x.shape[-1] // self.heads)).transpose(1, 2)
        read = F.scaled_dot_product_attention(
            split(self.q(query)), split(self.k(memory)), split(self.v(memory)))
        return self.o(read.transpose(1, 2).flatten(2))


def norm(x):
    return F.layer_norm(x.float(), (x.shape[-1],))


class SourceMemory(nn.Module):
    def __init__(self, qwen_width=4096, width=3072, heads=32, queries=256,
                 rounds=2):
        super().__init__()
        self.rounds = rounds
        self.seed = nn.Parameter(torch.randn(1, queries, qwen_width) * .02)
        self.read = Attention(qwen_width, heads)
        self.exchange = Attention(qwen_width, heads)
        self.ffn = nn.Sequential(nn.Linear(qwen_width, 2*qwen_width, bias=False),
                                 nn.GELU(), nn.Linear(2*qwen_width, qwen_width, bias=False))
        self.back_to_words = Attention(qwen_width, heads)
        # A necessary Qwen->Wan interface, never a narrow internal bottleneck.
        self.word_update = nn.Linear(qwen_width, width, bias=False)
        nn.init.zeros_(self.word_update.weight)

    def forward(self, words, request, native_words):
        if words.ndim == 2:
            words, request, native_words = words[None], request[None], native_words[None]
        if words.shape[:2] != native_words.shape[:2] or not words.shape[1]:
            raise ValueError('All native/Qwen source words must remain aligned')
        full_context = torch.cat((request, words), dim=1)
        q = self.seed.expand(words.shape[0], -1, -1)
        for _ in range(self.rounds):
            q = q + self.read(norm(q), norm(full_context))
            q = q + self.exchange(norm(q), norm(q))
            q = q + self.ffn(norm(q))
        # Word identity is retained at the output. No pooling to a slot mean.
        enriched = words + self.back_to_words(norm(words), norm(q))
        memory = native_words + self.word_update(norm(enriched))
        return memory
