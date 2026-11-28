"""Full-source word queries, two independently parameterized enhancement blocks."""
import torch
from torch import nn
from torch.nn import functional as F


def norm(x):
    return F.layer_norm(x.float(), (x.shape[-1],))


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        if width % heads:
            raise ValueError('Source width must divide into heads')
        self.heads = heads
        for name in ('q', 'k', 'v', 'o'):
            setattr(self, name, nn.Linear(width, width, bias=False))

    def forward(self, query, memory):
        def split(x):
            return x.unflatten(-1, (self.heads, x.shape[-1]//self.heads)).transpose(1, 2)
        x = F.scaled_dot_product_attention(split(self.q(query)), split(self.k(memory)),
                                          split(self.v(memory)))
        return self.o(x.transpose(1, 2).flatten(2))


class WordEnhancement(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.attention = Attention(width, heads)
        self.ffn = nn.Sequential(nn.Linear(width, 2*width, bias=False), nn.GELU(),
                                 nn.Linear(2*width, width, bias=False))

    def forward(self, words, context):
        words = words + self.attention(norm(words), norm(context))
        return words + self.ffn(norm(words))


class SourceMemory(nn.Module):
    def __init__(self, qwen_width=4096, width=3072, heads=32, rounds=2):
        super().__init__()
        if rounds != 2:
            raise ValueError('This candidate uses two independent source enhancement blocks')
        self.blocks = nn.ModuleList([WordEnhancement(qwen_width, heads) for _ in range(rounds)])
        self.word_update = nn.Linear(qwen_width, width, bias=False)
        nn.init.zeros_(self.word_update.weight)

    def forward(self, words, request, native_words):
        if words.ndim == 2:
            words, request, native_words = words[None], request[None], native_words[None]
        if words.shape[:2] != native_words.shape[:2] or words.shape[1] == 0:
            raise ValueError('Complete source/native word correspondence is required')
        context = torch.cat((request, words), dim=1)
        enhanced = words
        for block in self.blocks:
            enhanced = block(enhanced, context)
        return native_words + self.word_update(norm(enhanced))
