"""Independent full-width source reads, native-value routing and local execution."""
import copy
import itertools
import math

import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .structural_route import conditional_route_loss
from .difference import DifferentialPhysicalBlock

MODES = ('normal', 'off', 'semantic_routing_off', 'local_execution_off')


def source_local_probabilities(visual_logits, word_compatibility, source_log_probability, valid):
    """Mix complete source-word routes AFTER their local visual normalization.

    Inputs: [B,H,Q,K], [B,H,Q,K,S], [B,H,Q,S], [Q,K].
    S is the existing reasoning word axis, not learned object/event slots.
    Each word determines a local visual distribution; the very same source
    probabilities used to read its value combine those distributions.
    """
    with torch.autocast(visual_logits.device.type, enabled=False):
        logits=visual_logits.float()[...,None]+word_compatibility.float()
        logits=logits.masked_fill(~valid[None,None,:,:,None],float('-inf'))
        per_word=logits.softmax(dim=-2)
        return (per_word*source_log_probability.float().exp()[...,None,:]).sum(-1)


def geometry(state, grid):
    shape = tuple(map(int, grid[0]))
    if state.shape[0] != 1 or grid.shape != (1, 3) or state.shape[1] != math.prod(shape):
        raise ValueError('Full-video token order or geometry differs')
    return shape


def video_encoding(state, grid, times):
    frames, height, width = geometry(state, grid)
    if times.shape != (1, frames) or not bool(torch.isfinite(times).all()):
        raise ValueError('One finite presentation timestamp per latent time required')
    seconds = times[0].float() - times[0, 0].float()
    if bool((seconds[1:] < seconds[:-1]).any()):
        raise ValueError('Video timestamps must be ordered')
    # Relative progress has an observed train/inference range. Absolute seconds
    # remain a pending data design decision, not an untested extrapolation.
    progress = seconds / seconds[-1].clamp_min(1e-8)
    half = math.ceil(state.shape[-1] / 2)
    frequency = torch.exp(torch.arange(half, device=state.device) *
                          (-math.log(10000.) / max(1, half-1)))
    phase = 2 * math.pi * progress[:, None] * frequency
    encoding = torch.cat((phase.sin(), phase.cos()), -1)[:, :state.shape[-1]]
    return encoding.repeat_interleave(height*width, 0)[None]


def relative_time_features(times, head_width):
    """Signed video-time offsets, not word order or denoising time.

    Features are zero at the same time. Invalid end-of-video neighbors are
    excluded by the executor's existing neighborhood validity mask.
    """
    seconds=times[0].float()-times[0,0].float()
    progress=seconds/seconds[-1].clamp_min(1e-8)
    centers=torch.arange(len(progress),device=times.device)
    neighbors=(centers[:,None]+torch.arange(-2,3,device=times.device)[None]).clamp(0,len(progress)-1)
    difference=progress[neighbors]-progress[:,None]
    half=math.ceil(head_width/2)
    frequency=torch.exp(torch.arange(half,device=times.device)*(-math.log(10000.)/max(1,half-1)))
    phase=2*math.pi*difference[...,None]*frequency
    return torch.cat((phase.sin(),phase.cos()-1),-1)[...,:head_width]


def source_time_logits(query, source_words, relative_features):
    """Current visual query x contextual reasoning x signed temporal relation.

    Shapes: [B,Q,H,D], [B,S,H,D], [Q,5,D] -> [B,H,Q,5,S].
    The full reasoning source axis survives until actual local execution.
    """
    with torch.autocast(query.device.type,enabled=False):
        return torch.einsum('bqhd,qld,bshd->bhqls',query.float(),relative_features.float(),
                            source_words.float())/math.sqrt(query.shape[-1])


def no_bias_copy(layer, *, trainable):
    result = nn.Linear(layer.in_features, layer.out_features, bias=False,
                       device=layer.weight.device, dtype=torch.float32)
    with torch.no_grad():
        result.weight.copy_(layer.weight.float())
    return result.requires_grad_(trainable)


class LocalContext(nn.Module):
    def __init__(self, width, temporal):
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        kernel = (3 if temporal else 1, 3, 3)
        padding = tuple(k//2 for k in kernel)
        self.conv = nn.Conv3d(width, width, kernel, padding=padding,
                              padding_mode='replicate', groups=width, bias=False)

    def forward(self, state, grid):
        shape = geometry(state, grid)
        x = self.norm(state).transpose(1, 2).reshape(1, state.shape[-1], *shape)
        return self.conv(x).flatten(2).transpose(1, 2)


class SourceReader(nn.Module):
    def __init__(self, block):
        super().__init__()
        native, width = block.cross_attn, block.dim
        self.heads = native.num_heads
        self.query_norm = copy.deepcopy(block.norm3).float().requires_grad_(True)
        for name in ('q', 'k', 'norm_q', 'norm_k'):
            setattr(self, name, copy.deepcopy(getattr(native, name)).float().requires_grad_(True))
        # The value at word j remains the native encoding of THAT source word.
        # Qwen enrichment changes source selection, never a free shared V vector.
        self.v = no_bias_copy(native.v, trainable=False)
        self.o = no_bias_copy(native.o, trainable=False)
        self.local_query = nn.Linear(width, width, bias=False)
        self.time_query = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.local_query.weight)
        nn.init.zeros_(self.time_query.weight)
        self.read_norm = nn.LayerNorm(width, elementwise_affine=False)

    def split(self, x):
        return x.unflatten(-1, (self.heads, x.shape[-1]//self.heads)).transpose(1, 2)

    def forward(self, semantic, local, memory, encoding):
        keys, values = memory
        if keys.shape != values.shape or keys.shape[1] == 0:
            raise ValueError('Enhanced address and native value must retain identical source words')
        normalized = self.query_norm(semantic)
        q = self.q(normalized) + self.local_query(local) + self.time_query(normalized*encoding)
        q=self.split(self.norm_q(q))
        k=self.split(self.norm_k(self.k(keys)))
        native_value=self.v(values)
        v=self.split(native_value)
        with torch.autocast(q.device.type,enabled=False):
            log_probability=(q.float()@k.float().transpose(-1,-2)/math.sqrt(q.shape[-1])).log_softmax(-1)
        read=log_probability.exp().to(v.dtype)@v
        read=self.read_norm(self.o(read.transpose(1,2).flatten(2)))
        # Keep individual source values available to the executor. Reconstructing
        # them from the pooled read would lose the distinction we need to retain.
        return read,log_probability,self.o(native_value)


class CaptionRouting(nn.Module):
    def __init__(self, width, chunk=64):
        super().__init__()
        self.read_query = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.read_query.weight)
        self.chunk = int(chunk)

    def forward(self, attention, native_query, context, read, text_length):
        """Change native caption probabilities; never duplicate native O bias."""
        heads = attention.num_heads
        split = lambda x: x.unflatten(-1, (heads, x.shape[-1]//heads)).transpose(1, 2)
        q = split(attention.norm_q(attention.q(native_query)))
        k = split(attention.norm_k(attention.k(context)))
        v = split(attention.v(context))
        r = split(self.read_query(read))
        if not 0 < text_length <= context.shape[1]:
            raise ValueError('Original caption length is outside the native context')
        pieces = []
        for begin in range(0, q.shape[2], self.chunk):
            end = begin+self.chunk
            logits_bias = torch.matmul(r[:, :, begin:end], k.transpose(-1, -2))/math.sqrt(q.shape[-1])
            logits_bias = logits_bias * (torch.arange(k.shape[2], device=k.device) < text_length)
            # Both calls must use the same masked CUDA kernel. Without an
            # explicit zero mask the native-vs-guided difference is nonzero
            # even when read_query is exactly zero (different SDPA backends).
            # The fused SDPA backward rejects the mask-only gradient layout
            # while native Q/K/V are frozen in the physical-only phase.
            # This small caption routing operation uses the math kernel in
            # both phases; the full Wan self attention remains unchanged.
            with sdpa_kernel(SDPBackend.MATH):
                base = F.scaled_dot_product_attention(q[:, :, begin:end], k, v,
                                                       attn_mask=torch.zeros_like(logits_bias))
                guided = F.scaled_dot_product_attention(q[:, :, begin:end], k, v,
                                                         attn_mask=logits_bias)
            pieces.append(guided-base)
        delta = torch.cat(pieces, 2).transpose(1, 2).flatten(2)
        return F.linear(delta, attention.o.weight, bias=None)


class LocalExecution(nn.Module):
    def __init__(self, block, *, temporal, chunk=64, checkpointing=True):
        super().__init__()
        width, native = block.dim, block.self_attn
        self.heads = native.num_heads
        self.chunk, self.checkpointing = int(chunk), checkpointing
        self.norm = copy.deepcopy(block.norm1).float().requires_grad_(True)
        for name in ('q', 'k', 'norm_q', 'norm_k'):
            setattr(self, name, copy.deepcopy(getattr(native, name)).float().requires_grad_(True))
        self.v = no_bias_copy(native.v, trainable=False)
        self.o = no_bias_copy(native.o, trainable=False)
        self.key_condition = nn.Linear(width, width, bias=False)
        # Source-word compatibility acts before local routing is pooled.
        with torch.no_grad():
            self.key_condition.weight.copy_(.1*torch.eye(width))
        self.time_condition=nn.Linear(width,width,bias=False) if temporal else None
        if self.time_condition is not None:
            nn.init.zeros_(self.time_condition.weight)
        self.condition = nn.Linear(width, width, bias=False)
        self.visual = nn.Linear(3*width, width, bias=False)
        self.output = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.output.weight)
        temporal_offsets = range(-2, 3) if temporal else (0,)
        offsets = set(itertools.product(temporal_offsets, range(-2, 3), range(-2, 3)))
        offsets.update((t, 2*y, 2*x) for t,y,x in
                       itertools.product(temporal_offsets, range(-2, 3), range(-2, 3)))
        self.register_buffer('offsets', torch.tensor(sorted(offsets), dtype=torch.long), persistent=False)
        self.register_buffer('temporal_offset_ids',self.offsets[:,0]+2,persistent=False)
        self._cached = None

    def neighbors(self, shape, device):
        key = (*shape, str(device))
        if self._cached is None or self._cached[0] != key:
            t,h,w = shape
            coords = torch.stack(torch.meshgrid(*(torch.arange(n, device=device) for n in shape),
                                                indexing='ij'), -1).reshape(-1, 3)
            positions = coords[:, None]+self.offsets.to(device)[None]
            sizes = torch.tensor(shape, device=device)
            valid = ((positions >= 0) & (positions < sizes)).all(-1)
            safe = torch.minimum(positions.clamp_min(0), sizes-1)
            indices = safe[..., 0]*(h*w)+safe[..., 1]*w+safe[..., 2]
            self._cached = (key, indices, valid)
        return self._cached[1:]

    def attend(self, query, key, value, indices, valid, target, start,
               source_log_probability,word_compatibility,temporal_query,temporal_words,
               time_features,cells_per_frame):
        keys, values = key[:, indices], value[:, indices]
        with torch.autocast(query.device.type, enabled=False):
            logits = torch.einsum('bmhd,bmkhd->bhmk',query.float(),keys.float())/math.sqrt(query.shape[-1])
            compatibility=word_compatibility[:,:,indices,:]
            if temporal_words is not None:
                frames=torch.arange(start,start+query.shape[1],device=query.device)//cells_per_frame
                temporal_bias=source_time_logits(temporal_query,temporal_words,time_features[frames])
                compatibility=compatibility+temporal_bias.index_select(-2,self.temporal_offset_ids)
            probability=source_local_probabilities(logits,compatibility,
                                                   source_log_probability,valid)
            numerator,denominator = conditional_route_loss(probability, target, indices, valid, self.offsets, start)
        # These exact probabilities are both supervised and executed.
        out = torch.einsum('bhmk,bmkhd->bmhd',probability.to(values.dtype),values)
        return out, numerator, denominator

    def forward(self, state, local, read, grid, freqs, source_log_probability,source_values,target=None,
                *,reasoning_words,video_times):
        from wan.modules.model import rope_apply
        shape = geometry(state, grid)
        if target is not None and target.geometry != shape:
            raise ValueError('Supervision and actual execution grid differ')
        features = self.norm(state).float()
        b,n,d = state.shape
        dims = (b,n,self.heads,d//self.heads)
        q=self.norm_q(self.q(features)).reshape(dims)
        k=self.norm_k(self.k(features)).reshape(dims)
        if source_log_probability.shape!=(b,self.heads,n,source_values.shape[1]):
            raise ValueError('Executor and source reader must retain the same heads and source words')
        source_keys=self.key_condition(F.layer_norm(source_values,(d,))).unflatten(-1,(self.heads,d//self.heads))
        # This is compatibility scoring, not a second word-value read. Video
        # coordinates belong only in visual Q/K RoPE, never on language words.
        with torch.autocast(state.device.type,enabled=False):
            word_compatibility=torch.einsum('bnhd,bshd->bhns',k.float(),source_keys.float())/math.sqrt(d//self.heads)
        temporal_query=q
        temporal_words=time_features=None
        if self.time_condition is not None:
            if reasoning_words.shape!=source_values.shape:
                raise ValueError('Temporal reasoning and source values must refer to identical words')
            temporal_words=self.time_condition(F.layer_norm(reasoning_words,(d,))).unflatten(-1,(self.heads,d//self.heads))
            time_features=relative_time_features(video_times,d//self.heads)
        q,k = rope_apply(q,grid,freqs),rope_apply(k,grid,freqs)
        v = self.v(features).reshape(dims)
        indices, valid = self.neighbors(shape,state.device)
        outputs, numerators, denominators = [], [], []
        for start in range(0,n,self.chunk):
            end = min(n,start+self.chunk)
            args = (q[:,start:end],k,v,indices[start:end],valid[start:end],target,start,
                    source_log_probability[:,:,start:end],word_compatibility,
                    temporal_query[:,start:end],temporal_words,time_features,shape[1]*shape[2])
            out,numerator,denominator = (checkpoint(self.attend,*args,use_reentrant=False)
                        if self.checkpointing and torch.is_grad_enabled() else self.attend(*args))
            outputs.append(out);numerators.append(numerator);denominators.append(denominator)
        context = self.o(torch.cat(outputs,1).flatten(2))
        visual = self.visual(torch.cat((features,context,local),-1))
        residual = self.output(F.silu(self.condition(read))*F.gelu(visual))
        return residual,torch.stack(numerators).sum()/torch.stack(denominators).sum().clamp_min(1e-8)


class PhysicalSite(nn.Module):
    def __init__(self, block, *, route_caption, execute, temporal, chunk=64, checkpointing=True):
        super().__init__()
        self.reader = SourceReader(block)
        self.local = LocalContext(block.dim, temporal)
        self.caption_route = CaptionRouting(block.dim,chunk) if route_caption else None
        self.execution = LocalExecution(block,temporal=temporal,chunk=chunk,
                                        checkpointing=checkpointing) if execute else None
        self.difference = DifferentialPhysicalBlock(block) if execute else None

    def read(self, semantic, memory, grid, times):
        local = self.local(semantic,grid)
        read,source_log_probability,source_values=self.reader(semantic,local,memory,video_encoding(semantic,grid,times))
        return read,local,source_log_probability,source_values,memory[0]
