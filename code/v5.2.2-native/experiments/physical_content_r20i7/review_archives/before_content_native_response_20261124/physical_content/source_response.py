"""R20IT7 source-response core; formal training and sampling remain unsubmitted.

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
from .lora import FrozenBaseLoRALinear


def source_weight_copy(layer):
    result = nn.Linear(layer.in_features, layer.out_features, bias=False,
                       device=layer.weight.device, dtype=torch.float32)
    with torch.no_grad():
        result.weight.copy_(layer.weight)
    return result.requires_grad_(False)


def video_time_encoding(state, grid, times):
    """IT6.4 seconds/progress/duration coordinates, separate from diffusion time."""
    frames, height, width = grid
    if tuple(times.shape) != (1, frames):
        raise ValueError('Use actual latent presentation times')
    times = times[0].to(device=state.device, dtype=torch.float32)
    if not bool(torch.isfinite(times).all()) or bool((times[1:] < times[:-1]).any()):
        raise ValueError('Presentation times must be finite and ordered')
    seconds = times-times[0]
    duration = seconds[-1]
    progress = seconds/duration if float(duration) > 0 else torch.zeros_like(seconds)
    coordinates = torch.stack((seconds, progress, torch.log1p(duration).expand_as(seconds)), -1)
    count = math.ceil(state.shape[-1]/6)
    frequency = torch.exp(torch.arange(count, device=state.device)*(-math.log(10000.)/max(1,count-1)))
    phase = 2*math.pi*coordinates[...,None]*frequency
    encoded = torch.cat((phase.sin(), phase.cos()), -1).flatten(1)[:, :state.shape[-1]]
    return encoded.repeat_interleave(height*width, dim=0)[None]


def response_tile(base, logp, log_mass, basis,
                  activation, source_chunk):
    total = torch.zeros_like(base)
    for begin in range(0, basis.shape[1], source_chunk):
        end = min(begin + source_chunk, basis.shape[1])
        mass = log_mass[:, :, begin:end]
        ratio = (logp[:, :, :, begin:end] - mass[:, None]).exp()
        shift = torch.einsum('bhqs,bshf->bqsf', ratio, basis[:, begin:end]).float()
        # Adding one in BF16 would round small nonzero modulations back to one,
        # leaving an apparent gradient path but an unchanged forward response.
        reference_input = base[:, :, None].expand_as(shift).contiguous()
        # Source content modulates existing native channels. It is not a second
        # additive hidden value that can respond independently of those channels.
        response = activation(reference_input * (1 + shift)) - activation(reference_input)
        total = total + (mass.exp()[..., None] * response).sum(dim=2)
    return total


def response_output(total, down_operator):
    if isinstance(down_operator, nn.Linear):
        return F.linear(total, down_operator.weight, bias=None)
    if isinstance(down_operator, FrozenBaseLoRALinear):
        # The reference and response use the same current effective FFN. Do not
        # silently discard phase-two LoRA, or add the base output bias twice.
        return down_operator(total, use_bias=False)
    raise TypeError('Unsupported Wan FFN output operator')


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
        self.query_norm = copy.deepcopy(native_block.norm3).float().requires_grad_(True)
        for name in ('q', 'k', 'norm_q', 'norm_k'):
            setattr(self, name, copy.deepcopy(getattr(native, name)).float().requires_grad_(True))
        self.v = source_weight_copy(native.v)
        self.o = source_weight_copy(native.o)
        self.source_shift = nn.Linear(self.width, self.hidden_width, bias=False)
        nn.init.zeros_(self.source_shift.weight)
        self.time_query = nn.Linear(self.width, self.width, bias=False)
        nn.init.zeros_(self.time_query.weight)

    def read(self, semantic, memory, encoding=None):
        keys, values = memory
        if keys.shape != values.shape or keys.shape[1] == 0:
            raise ValueError('Nonempty corresponding source keys and values required')
        def split(x):
            return x.unflatten(-1, (self.heads, self.width // self.heads)).transpose(1, 2)
        normalized = self.query_norm(semantic)
        query = self.q(normalized)
        if encoding is not None:
            query = query + self.time_query(normalized*encoding)
        q = split(self.norm_q(query))
        k = split(self.norm_k(self.k(keys)))
        # .float() alone does not override matmul autocast. Keep normalized
        # probabilities and the cross-head source masses in FP32.
        with torch.autocast(semantic.device.type,enabled=False):
            logp = (q.float() @ k.float().transpose(-1, -2)
                    / math.sqrt(self.width // self.heads)).log_softmax(-1)
        values = self.v(values).unflatten(-1, (self.heads, self.width // self.heads))
        return logp, values

    def source_basis(self, values):
        # Precompute U O_h V_{h,j}; do not run a full FFN matrix per video-word pair.
        mapping = (self.source_shift.weight @ self.o.weight).reshape(
            self.hidden_width, self.heads, self.width // self.heads)
        return torch.einsum('bshd,fhd->bshf', values, mapping)

    def forward(self, semantic, ffn_input, memory, native_ffn, ffn_gate, grid,
                video_times=None, preactivation=None):
        if math.prod(grid) != semantic.shape[1]:
            raise ValueError('Video geometry must match the actual token sequence')
        encoding = video_time_encoding(semantic, grid, video_times) if video_times is not None else None
        logp, values = self.read(semantic, memory, encoding)
        basis = self.source_basis(values)
        log_mass = torch.logsumexp(logp, dim=1) - math.log(self.heads)
        up, activation, down = native_ffn
        # The full model supplies its already-computed same-layer activation.
        # A standalone executor computes this once, not once per query tile.
        base = (up(ffn_input) if preactivation is None else preactivation).float()
        pieces = []
        for start in range(0, semantic.shape[1], self.query_chunk):
            stop = min(start + self.query_chunk, semantic.shape[1])
            # Source selection uses the existing post-text video state. No
            # separate neighborhood query, value writer or channel gain.
            args = (base[:, start:stop], logp[:, :, start:stop], log_mass[:, start:stop],
                    basis, activation, self.source_chunk)
            # Explicit tensor arguments avoid capturing a loop's final slice at
            # backward recomputation. Tiling alone does not save autograd memory.
            pieces.append(checkpoint(response_tile, *args, use_reentrant=False)
                          if self.checkpointing and torch.is_grad_enabled()
                          else response_tile(*args))
        # Down-projection is linear: concatenate complete source responses and
        # project once. It retains the current LoRA and excludes output bias.
        return response_output(torch.cat(pieces, dim=1), down) * ffn_gate


def process_noise_levels(sigma, frames):
    """Candidate full-video context task: early light noise, later stronger noise.

    Values are each frame's own noise levels; the FM target remains epsilon-z.
    This is not a physical-write gain schedule or an autoregressive rollout.
    """
    progress = torch.linspace(0, 1, frames, device=sigma.device, dtype=sigma.dtype)
    return sigma * (0.25 + 0.75 * progress)


def token_noise_levels(frame_sigma, height, width):
    return frame_sigma.repeat_interleave(height * width)
