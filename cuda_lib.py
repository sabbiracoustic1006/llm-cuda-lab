# Builds the .cu files with nvcc into one shared library and calls the kernels on PyTorch tensors.
# PyTorch owns the GPU memory. The kernels get the raw pointers (tensor.data_ptr()).
import ctypes
import os
import subprocess

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
_lib = None


def build(names=("quant", "lora", "logprob", "dpo")):
    """Compile kernels/<name>.cu files into build/libkernels.so and load it."""
    global _lib
    os.makedirs(os.path.join(HERE, "build"), exist_ok=True)
    out = os.path.join(HERE, "build", "libkernels.so")
    srcs = [os.path.join(HERE, "kernels", n + ".cu") for n in names]
    subprocess.run(["nvcc", "-O3", "-shared", "-Xcompiler", "-fPIC", "-o", out] + srcs, check=True)
    torch.zeros(1, device="cuda")              # make sure PyTorch has started CUDA first
    _lib = ctypes.CDLL(out)
    return _lib


def ptr(t):
    assert t.is_cuda and t.is_contiguous()
    return ctypes.c_void_p(t.data_ptr())


def check():
    err = _lib.last_cuda_error()
    assert err == 0, f"CUDA error {err}"


I64 = ctypes.c_longlong


# ---------------------------------------------------------------- quantization
def quant_scales(w, group_size, qmax):
    n = w.numel()
    scales = torch.empty((n + group_size - 1) // group_size, dtype=torch.float32, device="cuda")
    _lib.quant_scales(ptr(w), ptr(scales), I64(group_size), I64(n), ctypes.c_float(qmax))
    return scales


def quantize(w, bits, group_size):
    """w: float32 GPU tensor. Returns (q, scales). INT8: 1 byte per weight. INT4: 1 byte per 2 weights."""
    n = w.numel()
    if bits == 8:
        scales = quant_scales(w, group_size, 127.0)
        q = torch.empty(n, dtype=torch.int8, device="cuda")
        _lib.quant_int8(ptr(w), ptr(q), ptr(scales), I64(group_size), I64(n))
    else:
        scales = quant_scales(w, group_size, 7.0)
        q = torch.empty((n + 1) // 2, dtype=torch.uint8, device="cuda")
        _lib.quant_int4(ptr(w), ptr(q), ptr(scales), I64(group_size), I64(n))
    return q, scales


def dequantize(q, scales, bits, group_size, shape):
    w = torch.empty(shape, dtype=torch.float32, device="cuda")
    n = w.numel()
    if bits == 8:
        _lib.dequant_int8(ptr(q), ptr(w), ptr(scales), I64(group_size), I64(n))
    else:
        _lib.dequant_int4(ptr(q), ptr(w), ptr(scales), I64(group_size), I64(n))
    return w


# ---------------------------------------------------------------- LoRA
class LoRAFn(torch.autograd.Function):
    """dy = s * (x A^T) B^T with our kernels. x: [n, d_in], A: [r, d_in], B: [d_out, r], all float32."""

    @staticmethod
    def forward(ctx, x, A, B, s):
        (n, d_in) = x.shape
        (d_out, r) = B.shape
        h = torch.empty(n, r, dtype=torch.float32, device="cuda")
        dy = torch.empty(n, d_out, dtype=torch.float32, device="cuda")
        _lib.lora_forward(ptr(x), ptr(A), ptr(B), ptr(h), ptr(dy), ctypes.c_float(s),
                          ctypes.c_int(n), ctypes.c_int(d_in), ctypes.c_int(d_out), ctypes.c_int(r))
        ctx.save_for_backward(x, A, B, h)
        ctx.s = s
        return dy

    @staticmethod
    def backward(ctx, g):
        (x, A, B, h) = ctx.saved_tensors
        (n, d_in) = x.shape
        (d_out, r) = B.shape
        g = g.contiguous()
        gh = torch.empty(n, r, dtype=torch.float32, device="cuda")
        dA = torch.empty_like(A)
        dB = torch.empty_like(B)
        dx = None
        dx_ptr = ctypes.c_void_p(0)
        if ctx.needs_input_grad[0]:
            dx = torch.empty_like(x)
            dx_ptr = ptr(dx)
        _lib.lora_backward(ptr(g), ptr(x), ptr(h), ptr(A), ptr(B), ptr(gh), ptr(dA), ptr(dB), dx_ptr,
                           ctypes.c_float(ctx.s), ctypes.c_int(n), ctypes.c_int(d_in), ctypes.c_int(d_out),
                           ctypes.c_int(r))
        return dx, dA, dB, None


# ---------------------------------------------------------------- log-probability of the chosen token
class TokenLogProbFn(torch.autograd.Function):
    """logp[i] = log softmax(logits[i])[y[i]]. logits: [n, V] float32, y: [n] int32."""

    @staticmethod
    def forward(ctx, logits, y):
        (n, V) = logits.shape
        logp = torch.empty(n, dtype=torch.float32, device="cuda")
        lse = torch.empty(n, dtype=torch.float32, device="cuda")
        _lib.logprob_forward(ptr(logits), ptr(y), ptr(logp), ptr(lse), ctypes.c_int(n), ctypes.c_int(V))
        ctx.save_for_backward(logits, y, lse)
        return logp

    @staticmethod
    def backward(ctx, g):
        (logits, y, lse) = ctx.saved_tensors
        (n, V) = logits.shape
        g = g.contiguous()
        dlogits = torch.empty_like(logits)
        _lib.logprob_backward(ptr(logits), ptr(y), ptr(lse), ptr(g), ptr(dlogits), ctypes.c_int(n), ctypes.c_int(V))
        return dlogits, None


def token_logprob(logits, y):
    return TokenLogProbFn.apply(logits.float().contiguous(), y.to(torch.int32).contiguous())


# ---------------------------------------------------------------- a frozen layer stored in 4 bits (for QLoRA)
class QuantLinearFn(torch.autograd.Function):
    """y = x W^T where W lives on the GPU as packed INT4. W is rebuilt by the kernel when needed,
    in the forward pass and again in the backward pass, and is never kept."""

    @staticmethod
    def forward(ctx, x, q, scales, group_size, shape):
        W = dequantize(q, scales, 4, group_size, shape).to(x.dtype)     # Rebuild the full-size weights from 4 bits
        ctx.q = q                                                       # Keep only the packed bytes for the backward pass
        ctx.scales = scales
        ctx.group_size = group_size
        ctx.shape = shape
        return x @ W.T                                                  # Use W once. It is freed when this function returns

    @staticmethod
    def backward(ctx, g):
        W = dequantize(ctx.q, ctx.scales, 4, ctx.group_size, ctx.shape).to(g.dtype)   # Rebuild the weights a second time
        return g @ W, None, None, None, None                            # Gradient for x only. The 4-bit weights do not learn


# ---------------------------------------------------------------- DPO
class SequenceSumFn(torch.autograd.Function):
    """seq[b] = sum over t of tok[b, t] * mask[b, t]. tok, mask: [B, T] float32."""

    @staticmethod
    def forward(ctx, tok, mask):
        (B, T) = tok.shape
        seq = torch.empty(B, dtype=torch.float32, device="cuda")
        _lib.seqsum_forward(ptr(tok), ptr(mask), ptr(seq), ctypes.c_int(B), ctypes.c_int(T))
        ctx.save_for_backward(mask)
        return seq

    @staticmethod
    def backward(ctx, g):
        (mask,) = ctx.saved_tensors
        (B, T) = mask.shape
        dtok = torch.empty_like(mask)
        _lib.seqsum_backward(ptr(g.contiguous()), ptr(mask), ptr(dtok), ctypes.c_int(B), ctypes.c_int(T))
        return dtok, None


def sequence_sum(tok, mask):
    return SequenceSumFn.apply(tok.contiguous(), mask.float().contiguous())


class DPOLossFn(torch.autograd.Function):
    """Per-pair DPO loss. All inputs: [n_pairs] float32. ref_w and ref_l are constants."""

    @staticmethod
    def forward(ctx, logp_w, logp_l, ref_w, ref_l, beta):
        n = logp_w.shape[0]
        loss = torch.empty(n, dtype=torch.float32, device="cuda")
        d_w = torch.empty(n, dtype=torch.float32, device="cuda")
        d_l = torch.empty(n, dtype=torch.float32, device="cuda")
        _lib.dpo_forward(ptr(logp_w), ptr(logp_l), ptr(ref_w), ptr(ref_l), ctypes.c_float(beta),
                         ptr(loss), ptr(d_w), ptr(d_l), ctypes.c_int(n))
        ctx.save_for_backward(d_w, d_l)
        return loss

    @staticmethod
    def backward(ctx, g):
        (d_w, d_l) = ctx.saved_tensors
        return g * d_w, g * d_l, None, None, None


def dpo_loss(logp_w, logp_l, ref_w, ref_l, beta):
    return DPOLossFn.apply(logp_w.contiguous(), logp_l.contiguous(), ref_w.contiguous(), ref_l.contiguous(), beta)
