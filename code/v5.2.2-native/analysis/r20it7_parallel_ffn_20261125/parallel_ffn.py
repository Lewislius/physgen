"""Independent, same-depth physical FFN response: isolated design prototype.

This is NOT connected to a submitted experiment. It addresses parameter
ownership and the native-FFN input contract, not proof of semantic grounding
or video quality. The ordinary Wan FFN is executed separately by the caller.
"""
import copy

import torch
from torch import nn
from torch.nn import functional as F


class ParallelPhysicalFFN(nn.Module):
    def __init__(self, native_block):
        super().__init__()
        # Copy before installing native LoRA. Copying a frozen module must not
        # accidentally leave the intended physical expert frozen as well.
        if not (isinstance(native_block.ffn[0], nn.Linear)
                and isinstance(native_block.ffn[2], nn.Linear)):
            raise TypeError('Initialize from official native FFN before LoRA wrapping')
        self.norm = copy.deepcopy(native_block.norm2).float().requires_grad_(True)
        self.up = copy.deepcopy(native_block.ffn[0]).float().requires_grad_(True)
        self.activation = copy.deepcopy(native_block.ffn[1])
        down = native_block.ffn[2]
        self.down = nn.Linear(down.in_features, down.out_features, bias=False,
                              device=down.weight.device, dtype=torch.float32)
        with torch.no_grad():
            self.down.weight.copy_(down.weight)
        # The physical output bias cancels between the two responses. Do not
        # keep an unused trainable bias, or add the native bias a second time.
        # No independent condition gain or zero output projection. The
        # reader's Qwen content projection is the sole neutral interface.

    def response(self, semantic, source_shift, ffn_shift, ffn_scale, ffn_gate):
        """G_phi(A_phi(h + s)) - G_phi(A_phi(h)), both with CURRENT phi.

        Both terms remain differentiable. Using the native FFN as reference,
        or detaching this reference, would create a source-independent update
        path. Native time modulation is reused; there is no learned output
        amplitude gate, cap, or fallback. Source shifts enter this expert's
        normalization, not the ordinary backbone FFN's input.
        """
        with torch.autocast(semantic.device.type, enabled=False):
            h, source_shift = semantic.float(), source_shift.float()
            baseline_norm = self.norm(h)
            changed_norm = self.norm(h + source_shift)
            visual = baseline_norm * (1 + ffn_scale.float()) + ffn_shift.float()
            operand = (changed_norm - baseline_norm) * (1 + ffn_scale.float())
            base = self.up(visual)
            change = F.linear(operand, self.up.weight, bias=None)
            hidden = self.activation(base + change) - self.activation(base)
            return self.down(hidden) * ffn_gate.float()

    def forward(self, semantic, read, ffn_shift, ffn_scale, ffn_gate):
        if semantic.shape != read.shape:
            raise ValueError('One full-width source read for each actual video token')
        return self.response(semantic, read, ffn_shift, ffn_scale, ffn_gate)


def native_and_physical_ffn(native, expert, semantic, read, shift, scale, gate):
    """The native input and output are unaffected by constructing the expert."""
    native_input = native.norm2(semantic).float() * (1 + scale) + shift
    native_output = semantic + native.ffn(native_input).float() * gate
    physical_delta = expert(semantic, read, shift, scale, gate)
    return native_output + physical_delta, native_output, physical_delta
