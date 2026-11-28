"""R20IT7 mathematical reference, not a training/inference implementation.

Source-conditioned responses are evaluated before source aggregation. Native
multi-head probabilities retain their own values; averaging head probabilities
and multiplying an unrelated full-width value would change that correspondence.
"""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def source_weight_copy(layer):
    result = nn.Linear(layer.in_features, layer.out_features, bias=False)
    with torch.no_grad():
        result.weight.copy_(layer.weight)
    return result.requires_grad_(False)


def response_tile(base, local_gain, logp, log_mass, basis,
                  activation, down_weight, source_chunk):
    total = torch.zeros_like(base)
    for begin in range(0, basis.shape[1], source_chunk):
        end = min(begin + source_chunk, basis.shape[1])
        mass = log_mass[:, :, begin:end]
        ratio = (logp[:, :, :, begin:end] - mass[:, None]).exp()
        shift = torch.einsum('bhqs,bshf->bqsf', ratio, basis[:, begin:end])
        shift = shift * local_gain[:, :, None]
        reference_input = base[:, :, None].expand_as(shift).contiguous()
        # Source content modulates existing native channels. It is not a second
        # additive hidden value that can respond independently of those channels.
        response = activation(reference_input * (1 + shift)) - activation(reference_input)
        total = total + (mass.exp()[..., None] * response).sum(dim=2)
    return F.linear(total, down_weight, bias=None)


class SourceKV(nn.Module):
    """Both updates preserve the same original source-word index."""
    def __init__(self, qwen_width, width):
        super().__init__()
        self.key_update = nn.Linear(qwen_width, width, bias=False)
        self.value_update = nn.Linear(qwen_width, width, bias=False)
        nn.init.zeros_(self.key_update.weight)
        nn.init.zeros_(self.value_update.weight)

    def forward(self, enhanced_words, native_words):
        if enhanced_words.shape[:2] != native_words.shape[:2]:
            raise ValueError('Source words must correspond before K/V projection')
        return (native_words + self.key_update(enhanced_words),
                native_words + self.value_update(enhanced_words))


class SourceFFNResponse(nn.Module):
    def __init__(self, native_block, query_chunk=16, source_chunk=8, checkpointing=True):
        super().__init__()
        native = native_block.cross_attn
        self.width = native_block.dim
        self.hidden_width = native_block.ffn_dim
        self.heads = native.num_heads
        self.query_chunk, self.source_chunk = query_chunk, source_chunk
        self.checkpointing = checkpointing
        self.query_norm = copy.deepcopy(native_block.norm3).requires_grad_(True)
        for name in ('q', 'k', 'norm_q', 'norm_k'):
            setattr(self, name, copy.deepcopy(getattr(native, name)).requires_grad_(True))
        self.v = source_weight_copy(native.v)
        self.o = source_weight_copy(native.o)
        self.source_shift = nn.Linear(self.width, self.hidden_width, bias=False)
        nn.init.zeros_(self.source_shift.weight)
        self.local_norm = copy.deepcopy(native_block.norm2).requires_grad_(True)
        self.local = nn.Conv3d(self.width, self.width, (1, 3, 3),
                               padding=(0, 1, 1), padding_mode='replicate',
                               groups=self.width, bias=False)
        with torch.no_grad():
            self.local.weight.fill_(1 / 8)
            self.local.weight[:, :, 0, 1, 1] = 0
        self.local_query = nn.Linear(self.width, self.width, bias=False)
        nn.init.zeros_(self.local_query.weight)

    def local_context(self, semantic, grid):
        if math.prod(grid) != semantic.shape[1]:
            raise ValueError('Local context must use the actual full-video patch grid')
        x = self.local_norm(semantic).transpose(1, 2).reshape(
            semantic.shape[0], self.width, *grid)
        return self.local(x).flatten(2).transpose(1, 2)

    def read(self, semantic, memory, local):
        keys, values = memory
        if keys.shape != values.shape or keys.shape[1] == 0:
            raise ValueError('Nonempty corresponding source keys and values required')
        def split(x):
            return x.unflatten(-1, (self.heads, self.width // self.heads)).transpose(1, 2)
        q = split(self.norm_q(self.q(self.query_norm(semantic)) + self.local_query(local)))
        k = split(self.norm_k(self.k(keys)))
        logp = (q.float() @ k.float().transpose(-1, -2)
                / math.sqrt(self.width // self.heads)).log_softmax(-1)
        values = self.v(values).unflatten(-1, (self.heads, self.width // self.heads))
        return logp, values

    def source_basis(self, values):
        # Precompute U O_h V_{h,j}; do not run a full FFN matrix per video-word pair.
        mapping = (self.source_shift.weight @ self.o.weight).reshape(
            self.hidden_width, self.heads, self.width // self.heads)
        return torch.einsum('bshd,fhd->bshf', values, mapping)

    def forward(self, semantic, ffn_input, memory, native_ffn, ffn_gate, grid):
        local = self.local_context(semantic, grid)
        logp, values = self.read(semantic, memory, local)
        basis = self.source_basis(values)
        log_mass = torch.logsumexp(logp, dim=1) - math.log(self.heads)
        up, activation, down = native_ffn
        pieces = []
        for start in range(0, semantic.shape[1], self.query_chunk):
            stop = min(start + self.query_chunk, semantic.shape[1])
            base = up(ffn_input[:, start:stop]).float()
            # Same-frame neighbors condition the source response, never supply
            # independently added video values or a second free output basis.
            local_gain = 1 + F.linear(local[:, start:stop], up.weight, bias=None)
            args = (base, local_gain, logp[:, :, start:stop], log_mass[:, start:stop],
                    basis, activation, down.weight, self.source_chunk)
            # Explicit tensor arguments avoid capturing a loop's final slice at
            # backward recomputation. Tiling alone does not save autograd memory.
            pieces.append(checkpoint(response_tile, *args, use_reentrant=False)
                          if self.checkpointing and torch.is_grad_enabled()
                          else response_tile(*args))
        return torch.cat(pieces, dim=1) * ffn_gate


def process_noise_levels(sigma, frames):
    """Candidate full-video context task: early light noise, later stronger noise.

    Values are each frame's own noise levels; the FM target remains epsilon-z.
    This is not a physical-write gain schedule or an autoregressive rollout.
    """
    progress = torch.linspace(0, 1, frames, device=sigma.device, dtype=sigma.dtype)
    return sigma * (0.25 + 0.75 * progress)


def token_noise_levels(frame_sigma, height, width):
    return frame_sigma.repeat_interleave(height * width)
