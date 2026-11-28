"""Independent native visual LoRA; original Wan matrices remain frozen."""
import math
import torch
from torch import nn
from torch.nn import functional as F

class FrozenBaseLoRALinear(nn.Module):
    """`W0(x) + (alpha/r) B(Ax)`, with an optional frozen W0 bias on a path.

    ``use_bias=False`` is used by C/D physical-value V/O and FFN operators.  It
    removes the *official base bias* for that call without modifying the base.
    """

    def __init__(self, base, rank, alpha):
        super().__init__()
        if rank <= 0 or alpha <= 0:
            raise ValueError('LoRA rank and alpha must be positive')
        if not isinstance(base, nn.Linear):
            raise TypeError('FrozenBaseLoRALinear requires an official nn.Linear')
        self.base = base.requires_grad_(False)
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank)
        device = base.weight.device
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, dtype=torch.float32, device=device))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32, device=device))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x, *, use_bias=True):
        # Keep the official base in the model's normal autocast path.  Only the
        # small adapter parameters are FP32; the incremental result is cast back.
        base_x = x.to(self.base.weight.dtype)
        base = F.linear(base_x, self.base.weight,
                        self.base.bias if use_bias and self.base.bias is not None else None)
        delta = F.linear(F.linear(x.to(self.lora_a.dtype), self.lora_a), self.lora_b)
        return base + (delta * self.scale).to(base.dtype)

    def extra_repr(self):
        return f'in={self.base.in_features}, out={self.base.out_features}, rank={self.rank}, scale={self.scale}'
