"""One source read per site: direct TAR output and condition-dependent local execution."""
import copy
import itertools
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

EXECUTION_MODES = ('normal', 'off', 'reasoning_output_off', 'local_execution_off',
                   'extended_neighborhood_off', 'time_condition_off')


def native_block_states(block, state, modulation, lengths, grid, freqs, context):
    shift, scale, gate, fs, fc, fg = (block.modulation.unsqueeze(0)+modulation.float()).unbind(2)
    features = block.norm1(state).float()*(1+scale)+shift
    state = state.float()+block.self_attn(features, lengths, grid, freqs).float()*gate
    semantic = state+block.cross_attn(block.norm3(state), context, None)
    output = semantic+block.ffn(block.norm2(semantic).float()*(1+fc)+fs).float()*fg
    return output, semantic, features


def video_shape(state, grid):
    if state.shape[0] != 1 or tuple(grid.shape) != (1, 3):
        raise ValueError('One complete video per microbatch')
    shape = tuple(map(int, grid[0]))
    if state.shape[1] != math.prod(shape):
        raise ValueError('Video geometry and token ordering disagree')
    return shape


def time_encoding(state, grid, times):
    t, h, w = video_shape(state, grid)
    if times is None or tuple(times.shape) != (1, t):
        raise ValueError('Provide actual latent endpoint times separately from diffusion sigma')
    times = times[0].to(device=state.device, dtype=torch.float32)
    if not bool(torch.isfinite(times).all()) or bool((times[1:] < times[:-1]).any()):
        raise ValueError('Video PTS must be finite and ordered')
    seconds = times-times[0]
    duration = seconds[-1]
    progress = seconds/duration.clamp_min(1e-8)
    coordinates = torch.stack((seconds, progress, torch.log1p(duration).expand_as(seconds)), -1)
    count = math.ceil(state.shape[-1]/6)
    frequencies = torch.exp(torch.arange(count, device=state.device)*(-math.log(10000.)/max(1, count-1)))
    phase = 2*math.pi*coordinates[..., None]*frequencies
    encoded = torch.cat((phase.sin(), phase.cos()), -1).flatten(1)[:, :state.shape[-1]]
    return encoded.repeat_interleave(h*w, dim=0)[None]


def no_bias_copy(layer):
    result = nn.Linear(layer.in_features, layer.out_features, bias=False,
                       device=layer.weight.device, dtype=torch.float32)
    with torch.no_grad():
        result.weight.copy_(layer.weight.float())
    return result


class LocalContext(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.conv = nn.Conv3d(width, width, 3, padding=1, padding_mode='replicate',
                              groups=width, bias=False)

    def forward(self, state, grid):
        shape = video_shape(state, grid)
        x = self.norm(state).transpose(1, 2).reshape(1, state.shape[-1], *shape)
        return self.conv(x).flatten(2).transpose(1, 2)


class ReasoningAttention(nn.Module):
    def __init__(self, block):
        super().__init__()
        native = block.cross_attn
        self.heads = native.num_heads
        self.query_norm = copy.deepcopy(block.norm3).float()
        self.q = copy.deepcopy(native.q).float()
        self.k = copy.deepcopy(native.k).float()
        self.v = no_bias_copy(native.v)
        self.o = no_bias_copy(native.o)
        self.norm_q = copy.deepcopy(native.norm_q).float()
        self.norm_k = copy.deepcopy(native.norm_k).float()
        self.local_query = nn.Linear(block.dim, block.dim, bias=False)
        self.time_query = nn.Linear(block.dim, block.dim, bias=False)
        nn.init.zeros_(self.local_query.weight)
        nn.init.zeros_(self.time_query.weight)

    def split(self, x):
        return x.unflatten(-1, (self.heads, x.shape[-1]//self.heads)).transpose(1, 2)

    def forward(self, semantic, local, memory, encoding, *, time_enabled=True):
        normalized = self.query_norm(semantic)
        query = self.q(normalized)+self.local_query(local)
        if time_enabled:
            query = query+self.time_query(normalized*encoding)
        attended = F.scaled_dot_product_attention(self.split(self.norm_q(query)),
            self.split(self.norm_k(self.k(memory))), self.split(self.v(memory)))
        return self.o(attended.transpose(1, 2).flatten(2))


class LocalInteraction(nn.Module):
    def __init__(self, block, query_chunk=64, checkpointing=True):
        super().__init__()
        native = block.self_attn
        self.heads, self.width = native.num_heads, block.dim
        self.query_chunk, self.checkpointing = int(query_chunk), bool(checkpointing)
        if self.query_chunk <= 0:
            raise ValueError('Positive local query chunk required')
        for name in ('q', 'k', 'v', 'o', 'norm_q', 'norm_k'):
            setattr(self, name, copy.deepcopy(getattr(native, name)).float())
        self.q_condition = nn.Linear(block.dim, block.dim, bias=False)
        self.k_condition = nn.Linear(block.dim, block.dim, bias=False)
        nn.init.zeros_(self.q_condition.weight)
        nn.init.zeros_(self.k_condition.weight)
        offsets = set(itertools.product(range(-2, 3), repeat=3))
        offsets.update((t, 2*y, 2*x) for t, y, x in itertools.product(range(-2, 3), repeat=3))
        self.register_buffer('offsets', torch.tensor(sorted(offsets), dtype=torch.long), persistent=False)
        self.register_buffer('_indices', torch.empty(0, dtype=torch.long), persistent=False)
        self.register_buffer('_valid', torch.empty(0, dtype=torch.bool), persistent=False)
        self._cache_geometry = None

    def neighborhood(self, shape, device, extended=True):
        key = (*shape, str(device))
        if self._cache_geometry != key:
            t, h, w = shape
            coordinates = torch.stack(torch.meshgrid(torch.arange(t, device=device),
                torch.arange(h, device=device), torch.arange(w, device=device), indexing='ij'), -1).reshape(-1, 3)
            positions = coordinates[:, None]+self.offsets.to(device)[None]
            sizes = torch.tensor(shape, device=device)
            valid = ((positions >= 0) & (positions < sizes)).all(-1)
            safe = torch.minimum(positions.clamp_min(0), sizes-1)
            self._indices = safe[..., 0]*(h*w)+safe[..., 1]*w+safe[..., 2]
            self._valid = valid
            self._cache_geometry = key
        valid = self._valid
        if not extended:
            valid = valid & (self.offsets.to(device).abs() <= 2).all(-1)[None]
        return self._indices, valid

    @staticmethod
    def attend(query, key, value, indices, valid):
        keys, values = key[:, indices], value[:, indices]
        with torch.autocast(query.device.type, enabled=False):
            logits = torch.einsum('bmhd,bmkhd->bhmk', query.float(), keys.float())/math.sqrt(query.shape[-1])
            logits = logits.masked_fill(~valid[None, None], float('-inf'))
            probability = logits.softmax(-1)
        return torch.einsum('bhmk,bmkhd->bmhd', probability.to(values.dtype), values)

    def forward(self, features, read, grid, freqs, *, extended=True):
        from wan.modules.model import rope_apply
        shape = video_shape(features, grid)
        b, n, d = features.shape
        split = (b, n, self.heads, d//self.heads)
        q = self.norm_q(self.q(features)+self.q_condition(read)).reshape(split)
        k = self.norm_k(self.k(features)+self.k_condition(read)).reshape(split)
        q, k = rope_apply(q, grid, freqs), rope_apply(k, grid, freqs)
        v = self.v(features).reshape(split)
        indices, valid = self.neighborhood(shape, features.device, extended)
        chunks = []
        for start in range(0, n, self.query_chunk):
            end = min(n, start+self.query_chunk)
            args = (q[:, start:end], k, v, indices[start:end], valid[start:end])
            out = (checkpoint(self.attend, *args, use_reentrant=False)
                   if self.checkpointing and torch.is_grad_enabled() else self.attend(*args))
            chunks.append(out)
        return self.o(torch.cat(chunks, dim=1).flatten(2))


class PhysicalExecution(nn.Module):
    def __init__(self, block, *, local_execution, query_chunk=64, checkpointing=True):
        super().__init__()
        d = block.dim
        self.local = LocalContext(d)
        self.reader = ReasoningAttention(block)
        self.reasoning_output = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.reasoning_output.weight)
        self.interaction = (LocalInteraction(block, query_chunk, checkpointing) if local_execution else None)
        if self.interaction is not None:
            self.condition = nn.Linear(d, d, bias=False)
            self.visual = nn.Linear(3*d, d, bias=False)
            self.output = nn.Linear(d, d, bias=False)
            nn.init.zeros_(self.output.weight)

    def forward(self, native_out, semantic, features, grid, freqs, memory, times,
                *, source_present=True, mode='normal'):
        if mode not in EXECUTION_MODES:
            raise ValueError(f'Unknown execution intervention: {mode}')
        if not source_present or mode == 'off':
            zero = torch.zeros_like(native_out)
            return zero, (zero.detach().sum(), zero.detach().sum())
        local = self.local(semantic, grid)
        encoding = time_encoding(semantic, grid, times)
        read = self.reader(semantic, local, memory, encoding, time_enabled=mode != 'time_condition_off')
        reason = self.reasoning_output(read)
        if mode == 'reasoning_output_off':
            reason = reason*0
        physical = torch.zeros_like(native_out)
        if self.interaction is not None and mode != 'local_execution_off':
            context = self.interaction(features, read, grid, freqs, extended=mode != 'extended_neighborhood_off')
            visual = self.visual(torch.cat((native_out, context, local), -1))
            physical = self.output(F.silu(self.condition(read))*F.gelu(visual))
        return reason+physical, (reason.detach().square().mean().sqrt(), physical.detach().square().mean().sqrt())
