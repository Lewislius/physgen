"""Full-width source-valued physical memory; queries select, not invent, values."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .r18e_reference.content import ContentBlock
from .r18e_reference.evidence import resample_words


class NativeAnchoredContent(nn.Module):
    def __init__(self, query_width=4096, width=3072, heads=32,
                 grounded_heads=16, slots=256, rounds=2, checkpointing=False,
                 source_scale=1.0, content_heads=24):
        super().__init__()
        if width % content_heads:
            raise ValueError('Full-width source memory must divide into native heads')
        self.seed = nn.Parameter(torch.randn(1, slots, query_width)*.02)
        self.block = ContentBlock(query_width, heads, grounded_heads)
        self.query_project = nn.Linear(query_width, width, bias=False)
        self.content_project = nn.Linear(query_width, width, bias=False)
        self.source_query = nn.Linear(width, width, bias=False)
        self.source_key = nn.Linear(width, width, bias=False)
        self.source_query_norm = nn.RMSNorm(width, eps=1e-6)
        self.source_key_norm = nn.RMSNorm(width, eps=1e-6)
        nn.init.zeros_(self.query_project.weight)
        nn.init.zeros_(self.content_project.weight)
        nn.init.eye_(self.source_query.weight)
        nn.init.eye_(self.source_key.weight)
        self.rounds, self.checkpointing = rounds, checkpointing
        self.content_heads = content_heads
        self.local_heads = content_heads*grounded_heads//heads
        if not 0 < self.local_heads < content_heads:
            raise ValueError('Retain relation-conditioned and whole-source heads')
        self.register_buffer('source_scale', torch.as_tensor(source_scale).detach().float().clone())

    def select(self, query, source, groups, word_groups):
        def split(x):
            return x.unflatten(-1, (self.content_heads, x.shape[-1]//self.content_heads)).transpose(1, 2)
        q = split(self.source_query_norm(self.source_query(query)))
        k = split(self.source_key_norm(self.source_key(source)))
        # SAME attention selects real source values for both C views.
        v = split(source)
        allowed = (groups[:, None] == word_groups[None, :])[None, None]
        local = F.scaled_dot_product_attention(q[:, :self.local_heads], k[:, :self.local_heads],
                                               v[:, :self.local_heads], attn_mask=allowed)
        global_read = F.scaled_dot_product_attention(q[:, self.local_heads:], k[:, self.local_heads:],
                                                     v[:, self.local_heads:])
        return torch.cat((local, global_read), 1).transpose(1, 2).flatten(2)

    def forward(self, words, request, native_words, word_groups):
        if words.ndim != 2 or request.ndim != 2 or native_words.ndim != 2:
            raise ValueError('Use unpadded source and request word sequences')
        if words.shape[0] != native_words.shape[0] or not words.shape[0]:
            raise ValueError('Aligned nonempty Qwen/native source words are required')
        anchor, groups, _ = resample_words(words, word_groups, self.seed.shape[1])
        native, native_groups, _ = resample_words(native_words, word_groups, self.seed.shape[1])
        if not torch.equal(groups, native_groups):
            raise ValueError('Native/Qwen lexical group correspondence differs')
        memory = torch.cat((request, words), 0)[None]
        mask = torch.ones(memory.shape[:2], dtype=torch.bool, device=words.device)
        state = anchor+self.seed
        for _ in range(self.rounds):
            args = (state, anchor, memory, mask, groups, words[None], word_groups)
            state = (checkpoint(self.block, *args, use_reentrant=False)
                     if self.checkpointing and torch.is_grad_enabled() else self.block(*args))
        query = native+self.query_project(state-anchor)
        source = native_words[None]+self.content_project(words[None])
        content = self.select(query, source, groups, word_groups)
        mean = content.mean(1, keepdim=True)
        specific = content-mean
        return dict(route=content, execute=content, native=native, groups=groups,
                    query_state=state, route_shared=mean, execute_shared=mean,
                    route_specific=specific, execute_specific=specific)

    def routing_fidelity(self, content):
        source = content['native'].detach().float().mean(1, keepdim=True)
        return ((content['route_shared'].float()-source).square().mean()
                / self.source_scale.square().clamp_min(1e-8))
