# LoRA and 4-bit layers that use our CUDA kernels.
import math

import torch
from torch import nn

import cuda_lib


class QuantLinear(nn.Module):
    """A frozen linear layer whose weight is stored as packed INT4 (2 weights per byte)."""

    def __init__(self, linear, group_size=128):
        super().__init__()
        w = linear.weight.detach().float().contiguous()
        self.shape = tuple(w.shape)                       # (d_out, d_in)
        self.group_size = group_size
        (q, scales) = cuda_lib.quantize(w, 4, group_size)
        self.register_buffer("q", q, persistent=False)
        self.register_buffer("scales", scales, persistent=False)
        self.bias = linear.bias

    def forward(self, x):
        flat = x.reshape(-1, self.shape[1])
        y = cuda_lib.QuantLinearFn.apply(flat, self.q, self.scales, self.group_size, self.shape)
        y = y.reshape(*x.shape[:-1], self.shape[0])
        if self.bias is not None:
            y = y + self.bias
        return y


def layer_shape(layer):
    if isinstance(layer, QuantLinear):
        return layer.shape
    return tuple(layer.weight.shape)


class LoRALinear(nn.Module):
    """A frozen linear layer plus the LoRA path  s * (x A^T) B^T.  Only A and B are trained."""

    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base = base
        (self.d_out, self.d_in) = layer_shape(base)
        self.A = nn.Parameter(torch.empty(r, self.d_in, dtype=torch.float32, device="cuda"))
        self.B = nn.Parameter(torch.zeros(self.d_out, r, dtype=torch.float32, device="cuda"))   # B = 0: no change at the start
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.s = alpha / r

    def forward(self, x):
        y = self.base(x)
        flat = x.reshape(-1, self.d_in).float().contiguous()          # [n, d_in], n = all tokens
        dy = cuda_lib.LoRAFn.apply(flat, self.A, self.B, self.s)      # our kernels
        return y + dy.reshape(*x.shape[:-1], self.d_out).to(y.dtype)


def block_children(model, kinds):
    """Layers of the given kinds inside the transformer blocks, as (parent module, attribute name, layer)."""
    out = []
    for block in model.model.layers:
        for parent in list(block.modules()):
            for (name, child) in list(parent.named_children()):
                if isinstance(child, kinds):
                    out.append((parent, name, child))
    return out


def quantize_base(model, group_size=128):
    """Replace every linear layer of the blocks by a 4-bit copy. The 16-bit weights are deleted."""
    for (parent, name, layer) in block_children(model, nn.Linear):
        setattr(parent, name, QuantLinear(layer, group_size))
    torch.cuda.empty_cache()


def add_lora(model, targets=("q_proj", "v_proj"), r=8, alpha=16):
    """Freeze the model and put a LoRA path on the target layers. Returns the trainable parameters."""
    for p in model.parameters():
        p.requires_grad_(False)
    params = []
    for (parent, name, layer) in block_children(model, (nn.Linear, QuantLinear)):
        if name in targets:
            lora = LoRALinear(layer, r, alpha)
            setattr(parent, name, lora)
            params += [lora.A, lora.B]
    return params
