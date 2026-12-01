# Check every kernel against plain PyTorch on small random inputs.
import torch

import cuda_lib

cuda_lib.build()
torch.manual_seed(0)

# LoRA forward and backward
(n, d_in, d_out, r, s) = (37, 96, 64, 8, 2.0)
x = torch.randn(n, d_in, device="cuda", requires_grad=True)
A = torch.randn(r, d_in, device="cuda", requires_grad=True)
B = torch.randn(d_out, r, device="cuda", requires_grad=True)
t = torch.randn(n, d_out, device="cuda")
ours = cuda_lib.LoRAFn.apply(x, A, B, s)
ref = s * (x @ A.T) @ B.T
(gx, gA, gB) = torch.autograd.grad((ours * t).sum(), (x, A, B))
(rx, rA, rB) = torch.autograd.grad((ref * t).sum(), (x, A, B))
cuda_lib.check()
for (name, a, b) in (("dy", ours, ref), ("dx", gx, rx), ("dA", gA, rA), ("dB", gB, rB)):
    err = ((a - b).abs().max() / b.abs().max()).item()
    print(f"lora {name}: max relative difference {err:.2e}")
    assert err < 1e-4

# log-probability of the chosen token
(n, V) = (29, 5000)
logits = (torch.randn(n, V, device="cuda") * 4).requires_grad_(True)
y = torch.randint(0, V, (n,), device="cuda")
w = torch.randn(n, device="cuda")
ours = cuda_lib.token_logprob(logits, y)
ref = torch.log_softmax(logits, dim=-1).gather(1, y[:, None])[:, 0]
(go,) = torch.autograd.grad((ours * w).sum(), logits)
(gr,) = torch.autograd.grad((ref * w).sum(), logits)
cuda_lib.check()
for (name, a, b) in (("logp", ours, ref), ("dlogits", go, gr)):
    err = ((a - b).abs().max() / b.abs().max()).item()
    print(f"logprob {name}: max relative difference {err:.2e}")
    assert err < 1e-4
# sum of token log-probs per sequence, and the DPO loss
(Bq, T, beta) = (6, 23, 0.1)
tokp = torch.randn(Bq, T, device="cuda", requires_grad=True)
mask = (torch.rand(Bq, T, device="cuda") > 0.4).float()
ref_w = torch.randn(3, device="cuda") * 5
ref_l = torch.randn(3, device="cuda") * 5
seq = cuda_lib.sequence_sum(tokp * 9, mask)
ours = cuda_lib.dpo_loss(seq[:3], seq[3:], ref_w, ref_l, beta)
seq_ref = (tokp * 9 * mask).sum(dim=1)
ref = -torch.nn.functional.logsigmoid(beta * ((seq_ref[:3] - ref_w) - (seq_ref[3:] - ref_l)))
(go,) = torch.autograd.grad(ours.mean(), tokp)
(gr,) = torch.autograd.grad(ref.mean(), tokp)
cuda_lib.check()
for (name, a, b) in (("loss", ours, ref), ("dtok", go, gr)):
    err = ((a - b).abs().max() / b.abs().max()).item()
    print(f"dpo {name}: max relative difference {err:.2e}")
    assert err < 1e-4
print("ALL KERNELS MATCH PYTORCH")
