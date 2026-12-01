# How fast are the simple kernels, next to PyTorch (cuBLAS), for the shapes of the real runs?
import json
import os
import time

import torch

import cuda_lib

cuda_lib.build()
torch.manual_seed(0)


def timed(fn, repeats=20):
    fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(repeats):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / repeats * 1000          # milliseconds


rows = []

# LoRA path of one q_proj layer: 4 sequences of about 470 tokens, d = 2048, rank 8
(n, d_in, d_out, r, s) = (1880, 2048, 2048, 8, 2.0)
x = torch.randn(n, d_in, device="cuda", requires_grad=True)
A = torch.randn(r, d_in, device="cuda", requires_grad=True)
B = torch.randn(d_out, r, device="cuda", requires_grad=True)
t = torch.randn(n, d_out, device="cuda")


def ours():
    torch.autograd.grad((cuda_lib.LoRAFn.apply(x, A, B, s) * t).sum(), (x, A, B))


def ref():
    torch.autograd.grad(((s * (x @ A.T) @ B.T) * t).sum(), (x, A, B))


rows.append({"what": "LoRA forward + backward, one layer (1880 tokens, d 2048, rank 8)",
             "ours_ms": round(timed(ours), 3), "pytorch_ms": round(timed(ref), 3)})

# log-probability of the chosen token: 48 answer tokens, vocabulary 151,936
(m, V) = (48, 151936)
logits = torch.randn(m, V, device="cuda", requires_grad=True)
y = torch.randint(0, V, (m,), device="cuda")


def ours_lp():
    torch.autograd.grad(cuda_lib.token_logprob(logits, y).sum(), logits)


def ref_lp():
    torch.autograd.grad(torch.log_softmax(logits, dim=-1).gather(1, y[:, None]).sum(), logits)


rows.append({"what": "token log-prob forward + backward (48 tokens, vocabulary 151,936)",
             "ours_ms": round(timed(ours_lp), 3), "pytorch_ms": round(timed(ref_lp), 3)})

# INT4 round trip of one MLP weight matrix (2048 x 11008 = 22.5 M weights), group size 128
w = torch.randn(11008, 2048, device="cuda") * 0.02


def ours_q():
    (q, sc) = cuda_lib.quantize(w, 4, 128)
    cuda_lib.dequantize(q, sc, 4, 128, w.shape)


def ref_q():
    g = w.reshape(-1, 128)
    sc = g.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 7.0
    (torch.round((g / sc).clamp(-7, 7)) * sc).reshape(w.shape)


rows.append({"what": "INT4 quantize + dequantize, 22.5 M weights, group 128 (PyTorch side: no bit packing)",
             "ours_ms": round(timed(ours_q), 3), "pytorch_ms": round(timed(ref_q), 3)})

for row in rows:
    print(row)
os.makedirs("results", exist_ok=True)
json.dump({"gpu": torch.cuda.get_device_name(0), "rows": rows}, open("results/bench.json", "w"), indent=1)
