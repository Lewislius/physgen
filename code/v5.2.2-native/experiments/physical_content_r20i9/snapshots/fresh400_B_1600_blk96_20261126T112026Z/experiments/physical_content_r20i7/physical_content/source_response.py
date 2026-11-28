"""Content-conditioned response in the current native FFN channel basis.

Source values contribute with their signed content. There is no expectation of
per-source GELU responses: that expectation can write from source variance even
when the read content cancels. Attention may still learn an uninformative read;
this algebraic change is not a guarantee of semantic or video-quality benefit.
"""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F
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


def native_linear_no_bias(value, operator):
    # Casting only the result to float is too late: BF16 may already have
    # rounded a source increment away. The native backbone still uses its
    # original precision; this context applies only to the extra source path.
    with torch.autocast(value.device.type, enabled=False):
        value = value.float()
        if isinstance(operator, nn.Linear):
            return F.linear(value, operator.weight.float(), bias=None)
        if isinstance(operator, FrozenBaseLoRALinear):
            # Include the current effective LoRA without its forward method's
            # cast back to the base dtype. Do not detach the adapter weights.
            base = F.linear(value, operator.base.weight.float(), bias=None)
            delta = F.linear(F.linear(value, operator.lora_a.float()), operator.lora_b.float())
            return base + delta * operator.scale
    raise TypeError('Unsupported Wan FFN output operator')


class SourceKV(nn.Module):
    """Native-addressed keys and a directly learned reasoning execution value.

    The native word anchors the address. The added physical response executes
    the Qwen value increment itself, without an independently learned gain on
    a fixed native value that can fit the task before Qwen values learn.
    """
    def __init__(self, qwen_width, width, sites=1):
        super().__init__()
        if sites<1:
            raise ValueError('One execution value projection per injection depth')
        self.key_update = nn.Linear(qwen_width, width, bias=False)
        self.value_updates = nn.ModuleList([nn.Linear(qwen_width,width,bias=False) for _ in range(sites)])
        nn.init.zeros_(self.key_update.weight)
        for projection in self.value_updates:
            nn.init.zeros_(projection.weight)

    def forward(self, enhanced_words, native_words):
        if enhanced_words.shape[:2] != native_words.shape[:2]:
            raise ValueError('Source words must correspond before K/V projection')
        with torch.autocast(enhanced_words.device.type, enabled=False):
            return (native_words.float() + self.key_update(enhanced_words.float()),
                    tuple(projection(enhanced_words.float()) for projection in self.value_updates))


class SourceFFNResponse(nn.Module):
    def __init__(self, native_block, source_width=None):
        super().__init__()
        native = native_block.cross_attn
        self.width = native_block.dim
        self.hidden_width = native_block.ffn_dim
        self.heads = native.num_heads
        self.query_norm = copy.deepcopy(native_block.norm3).float().requires_grad_(True)
        for name in ('q', 'k', 'norm_q', 'norm_k'):
            setattr(self, name, copy.deepcopy(getattr(native, name)).float().requires_grad_(True))
        self.v = source_weight_copy(native.v)
        self.o = source_weight_copy(native.o)
        # The source value bridge is the sole zero-initialized write interface.
        # There is no learned source-independent channel gain. All channels of
        # the current native FFN remain available to the content response.
        self.time_query = nn.Linear(self.width, self.width, bias=False)
        nn.init.zeros_(self.time_query.weight)
        # Each depth owns its decoder. It receives only the read that actually
        # drives the native FFN, never the source target, video features or an
        # index embedding. Used for training, omitted from ordinary inference.
        self.content_decoder = nn.Linear(self.width, source_width or self.width, bias=False)

    def read(self, semantic, memory, encoding=None):
        keys, values = memory
        if keys.shape != values.shape or keys.shape[1] == 0:
            raise ValueError('Nonempty corresponding source keys and values required')
        def split(x):
            return x.unflatten(-1, (self.heads, self.width // self.heads)).transpose(1, 2)
        # Keep the projections as well as the attention probabilities in FP32:
        # otherwise native + small Qwen increments can have identical forward
        # values while still reporting nonzero gradients through the cast.
        with torch.autocast(semantic.device.type,enabled=False):
            normalized = self.query_norm(semantic.float())
            query = self.q(normalized)
            if encoding is not None:
                query = query + self.time_query(normalized*encoding.float())
            q = split(self.norm_q(query))
            k = split(self.norm_k(self.k(keys.float())))
            logp = (q @ k.transpose(-1, -2)
                    / math.sqrt(self.width // self.heads)).log_softmax(-1)
            values = self.v(values.float()).unflatten(-1, (self.heads, self.width // self.heads))
        return logp, values

    def read_content(self, logp, values, *, return_heads=False):
        # Each head keeps its own probabilities and values until concatenation.
        # All source words participate; this is a state-dependent multihead read,
        # not a single pooled reasoning vector broadcast to all video positions.
        with torch.autocast(logp.device.type, enabled=False):
            attended = logp.exp() @ values.float().transpose(1, 2)
            read = self.o(attended.transpose(1, 2).flatten(2))
        return (read, attended) if return_heads else read

    def recover_source(self, logp, attended, target, support):
        """Reconstruct distinct original words through the executed read.

        A^T pools the video reads assigned to each source word. Column
        normalization prevents a constant read from encoding word identity
        through attention mass alone. Letterbox/padded video positions cannot
        hide a second, unsupervised copy of the source.
        """
        with torch.autocast(logp.device.type, enabled=False):
            target = target.detach().float()
            if target.shape[:2] != (logp.shape[0], logp.shape[-1]):
                raise ValueError('Recover every original source word in its original order')
            if support.shape != (logp.shape[0], logp.shape[-2]):
                raise ValueError('Source recovery uses the actual valid video tokens')
            # The reverse assignment is an observation of the actual read,
            # not another learned route to the answer. Gradients still reach
            # the forward attention through `attended`; they cannot lower the
            # loss merely by relabeling which reads get pooled for a word.
            probabilities = logp.detach().exp() * support[:, None, :, None].float()
            mass = probabilities.sum(-2)[..., None]
            pooled = probabilities.transpose(-1, -2) @ attended.float()
            pooled = pooled / (mass + 1e-8)
            words = self.o(pooled.transpose(1, 2).flatten(2))
            reconstructed = self.content_decoder(words)
            # Normalize an ordinary reconstruction error by the target's own
            # variation. Similar target words need not be pushed apart. The
            # energy term also permits truly identical targets without a huge
            # divisor or any artificial diversity requirement.
            variance = (target-target.mean(1, keepdim=True)).square().mean()
            energy = target.square().mean()
            scale = variance + .1*energy + 1e-8
            return (reconstructed-target).square().mean()/scale

    def forward(self, semantic, ffn_input, memory, native_ffn, ffn_gate, grid,
                video_times=None, preactivation=None, source_target=None, source_support=None):
        if math.prod(grid) != semantic.shape[1]:
            raise ValueError('Video geometry must match the actual token sequence')
        encoding = video_time_encoding(semantic, grid, video_times) if video_times is not None else None
        logp, values = self.read(semantic, memory, encoding)
        up, activation, down = native_ffn
        base = up(ffn_input) if preactivation is None else preactivation
        if source_target is None:
            read = self.read_content(logp, values)
        else:
            read, attended = self.read_content(logp, values, return_heads=True)
        content_channels = native_linear_no_bias(read, up).float()
        # Content can change which hidden channels activate, not just scale
        # channels that the visual input already activated. Both responses use
        # the same current FFN (including LoRA); zero content gives zero delta
        # even after training. Apply nonlinearity after the actual source read,
        # never independently per word before averaging.
        with torch.autocast(base.device.type, enabled=False):
            baseline = base.float()
            response = activation(baseline+content_channels)-activation(baseline)
        delta = native_linear_no_bias(response, down).float() * ffn_gate
        if source_target is None:
            return delta
        return delta, self.recover_source(logp, attended, source_target, source_support)


def token_noise_levels(frame_sigma, height, width):
    return frame_sigma.repeat_interleave(height * width)
