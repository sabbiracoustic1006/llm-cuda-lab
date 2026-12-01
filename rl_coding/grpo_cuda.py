# Builds kernels/grpo.cu with nvcc and calls the GRPO kernels on PyTorch tensors (ctypes + data_ptr).
# PyTorch owns the GPU memory and the default stream. The kernels only get raw pointers.
import ctypes
import os
import subprocess

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
I64 = ctypes.c_longlong
F32 = ctypes.c_float
_lib = None


def build():
    """Compile kernels/grpo.cu into build/libgrpo.so and load it."""
    global _lib
    os.makedirs(os.path.join(HERE, "build"), exist_ok=True)
    out = os.path.join(HERE, "build", "libgrpo.so")
    src = os.path.join(HERE, "kernels", "grpo.cu")
    subprocess.run(["nvcc", "-O3", "-shared", "-Xcompiler", "-fPIC", "-o", out, src], check=True)
    torch.zeros(1, device="cuda")              # make sure PyTorch has started CUDA first
    _lib = ctypes.CDLL(out)
    return _lib


def ptr(t):
    assert t.is_cuda and t.is_contiguous() and t.dtype == torch.float32
    return ctypes.c_void_p(t.data_ptr())


def check():
    err = _lib.last_cuda_error()
    assert err == 0, f"CUDA error {err}"


def group_advantage(rewards, G, eps=1e-4):
    """rewards: (n_groups * G,) float32 on the GPU. Returns the advantages, same shape."""
    rewards = rewards.float().contiguous()
    adv = torch.empty_like(rewards)
    n_groups = rewards.numel() // G
    _lib.group_advantage(ptr(rewards), ptr(adv), I64(n_groups), I64(G), F32(eps))
    return adv


class GRPOLoss(torch.autograd.Function):
    """loss = mean over answer tokens of the clipped PG term + beta * KL.
    The CUDA kernel computes the loss AND d loss / d new_lp in one pass. backward() only
    multiplies that saved gradient by the incoming gradient (the chain rule)."""

    @staticmethod
    def forward(ctx, new_lp, old_lp, ref_lp, mask, adv, clip_eps, beta, scale):
        N, T = new_lp.shape
        grad = torch.empty_like(new_lp)                         # (N, T)
        stats = torch.zeros(3, device=new_lp.device)            # loss, kl, clip fraction
        ref_ptr = ptr(ref_lp) if ref_lp is not None else None   # NULL when beta = 0
        _lib.grpo_loss(ptr(new_lp), ptr(old_lp), ref_ptr, ptr(mask), ptr(adv), ptr(grad), ptr(stats),
                       I64(N), I64(T), F32(clip_eps), F32(beta), F32(scale))
        ctx.save_for_backward(grad)
        loss, kl, clip_frac = stats[0].clone(), stats[1].clone(), stats[2].clone()
        ctx.mark_non_differentiable(kl, clip_frac)
        return loss, kl, clip_frac

    @staticmethod
    def backward(ctx, grad_loss, grad_kl, grad_clip):
        (grad,) = ctx.saved_tensors
        return grad * grad_loss, None, None, None, None, None, None, None


def grpo_loss(new_lp, old_lp, ref_lp, mask, adv, clip_eps=0.2, beta=0.0, scale=None):
    """new_lp, old_lp, ref_lp, mask: (N, T). adv: (N,). Returns (loss, kl, clip_frac).
    scale defaults to 1 / (number of answer tokens), so the loss is a mean per token."""
    mask = mask.float().contiguous()
    if scale is None:
        scale = 1.0 / max(mask.sum().item(), 1.0)
    new_lp = new_lp.float().contiguous()                    # stays in the autograd graph
    old_lp = old_lp.detach().float().contiguous()
    if ref_lp is not None:
        ref_lp = ref_lp.detach().float().contiguous()
    adv = adv.detach().float().contiguous()
    return GRPOLoss.apply(new_lp, old_lp, ref_lp, mask, adv, float(clip_eps), float(beta), float(scale))


# ---------------------------------------------------------------- plain PyTorch references (tests)
def group_advantage_ref(rewards, G, eps=1e-4):
    r = rewards.float().view(-1, G)                         # (n_groups, G)
    mean = r.mean(dim=1, keepdim=True)
    std = ((r - mean) ** 2).mean(dim=1, keepdim=True).sqrt()
    return ((r - mean) / (std + eps)).view(-1)


def grpo_loss_ref(new_lp, old_lp, ref_lp, mask, adv, clip_eps=0.2, beta=0.0):
    ratio = torch.exp(new_lp - old_lp)                       # (N, T)
    A = adv[:, None]                                         # (N, 1)
    pg = -torch.min(ratio * A, torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * A)
    per_token = pg
    if beta > 0:
        d = ref_lp - new_lp
        per_token = pg + beta * (torch.exp(d) - d - 1)
    return (per_token * mask).sum() / mask.sum()
