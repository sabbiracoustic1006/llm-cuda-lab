# Checks the CUDA GRPO kernels against plain PyTorch (values and gradients). Run before training.
import torch

import grpo_cuda


def check_advantage():
    G = 8
    rewards = torch.rand(16 * G, device="cuda")              # (128,)
    rewards[:G] = 0.5                                         # a group where all answers tie -> A = 0
    rewards[G:2 * G] = torch.tensor([0, 0, 0, 1, 0, 0, 1, 0], dtype=torch.float32)
    got = grpo_cuda.group_advantage(rewards, G)
    want = grpo_cuda.group_advantage_ref(rewards, G)
    grpo_cuda.check()
    assert torch.allclose(got, want, rtol=1e-5, atol=1e-5), (got - want).abs().max()
    assert got[:G].abs().max() == 0
    return (got - want).abs().max().item()


def random_inputs(N, T):
    new_lp = -torch.rand(N, T, device="cuda") * 3             # log-probs are <= 0
    old_lp = new_lp + 0.4 * torch.randn(N, T, device="cuda")  # big moves, so some ratios get clipped
    ref_lp = new_lp + 0.3 * torch.randn(N, T, device="cuda")
    mask = (torch.rand(N, T, device="cuda") > 0.2).float()    # some padding
    adv = torch.randn(N, device="cuda")
    return new_lp, old_lp, ref_lp, mask, adv


def check_loss(beta):
    N, T = 24, 300
    new_lp, old_lp, ref_lp, mask, adv = random_inputs(N, T)

    x1 = new_lp.clone().requires_grad_(True)
    loss, kl, clip_frac = grpo_cuda.grpo_loss(x1, old_lp, ref_lp, mask, adv, 0.2, beta)
    loss.backward()
    grpo_cuda.check()

    x2 = new_lp.clone().requires_grad_(True)
    want = grpo_cuda.grpo_loss_ref(x2, old_lp, ref_lp, mask, adv, 0.2, beta)
    want.backward()

    assert torch.allclose(loss, want, rtol=1e-4, atol=1e-6), (loss.item(), want.item())
    assert torch.allclose(x1.grad, x2.grad, rtol=1e-4, atol=1e-7), (x1.grad - x2.grad).abs().max()
    assert 0.05 < clip_frac.item() < 0.95                     # the clipped branch was really tested
    return abs(loss.item() - want.item()), (x1.grad - x2.grad).abs().max().item(), clip_frac.item()


def check_all():
    if grpo_cuda._lib is None:
        grpo_cuda.build()
    out = {"advantage_max_err": check_advantage()}
    for beta in (0.0, 0.04):
        loss_err, grad_err, clip_frac = check_loss(beta)
        out[f"beta={beta}"] = {"loss_err": loss_err, "grad_max_err": grad_err, "clip_frac": round(clip_frac, 3)}
    print("KERNEL CHECK OK", out)
    return out


if __name__ == "__main__":
    check_all()
