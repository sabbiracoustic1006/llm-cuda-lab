# GRPO on MBPP coding problems with Qwen2.5-3B-Instruct + LoRA. The GRPO math runs in our CUDA kernels.
# One training step:
#   1. take B prompts, sample G answers for each (one batched generate call, KV cache)
#   2. run every answer against the unit tests in the sandbox -> reward = fraction of asserts passed
#   3. CUDA kernel: group-relative advantage A = (r - group mean) / (group std + eps)
#   4. drop groups where all G rewards are equal (A = 0 for all: no learning signal)
#   5. old log-probs (current policy) and reference log-probs (LoRA off), no gradient
#   6. `minibatches` optimizer steps; the loss and its gradient d loss / d log-prob come from the CUDA kernel
import argparse
import json
import os
import random
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # less memory fragmentation
import torch

import grpo_cuda
import test_kernels
from eval_mbpp import evaluate
from mbpp_data import load_mbpp, make_prompt
from policy import generate, half_dtype, load_policy, token_logps, trim, versions
from sandbox import WORKERS, score_many


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--prompts_per_step", type=int, default=16)     # B
    ap.add_argument("--group_size", type=int, default=8)            # G
    ap.add_argument("--max_new_tokens", type=int, default=256)      # answer cap while training (mean is ~50)
    ap.add_argument("--eval_max_new_tokens", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--clip_eps", type=float, default=0.2)
    ap.add_argument("--beta", type=float, default=0.04)             # KL weight
    ap.add_argument("--adv_eps", type=float, default=1e-4)
    ap.add_argument("--minibatches", type=int, default=2)           # optimizer steps per generation round
    ap.add_argument("--token_budget", type=int, default=2048)       # rows * longest answer per micro-batch
    ap.add_argument("--max_micro_rows", type=int, default=16)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--grad_ckpt", type=int, default=1)
    ap.add_argument("--n_eval", type=int, default=500)
    ap.add_argument("--eval_every", type=int, default=50)
    ap.add_argument("--eval_batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/train_log.json")
    ap.add_argument("--ckpt", default="ckpt")
    return ap.parse_args()


class PromptStream:
    """Goes through the RL prompts in a shuffled order, epoch after epoch."""

    def __init__(self, problems, seed):
        self.problems = problems
        self.rand = random.Random(seed)
        self.order = []

    def take(self, k):
        out = []
        while len(out) < k:
            if not self.order:
                self.order = list(range(len(self.problems)))
                self.rand.shuffle(self.order)
            out.append(self.problems[self.order.pop()])
        return out


def kept_rows(rewards, G):
    """Rows of the groups whose G rewards are not all equal."""
    rows = []
    for g in range(len(rewards) // G):
        group = rewards[g * G:(g + 1) * G]
        if max(group) > min(group):
            rows += list(range(g * G, (g + 1) * G))
    return rows


def plan_batches(rows, lengths, args):
    """Shuffle the kept rows and split them into `minibatches` optimizer steps. Split each minibatch
    into micro-batches of similar answer length, with rows * longest answer <= token_budget."""
    order = rows[:]
    random.shuffle(order)
    mb_size = (len(order) + args.minibatches - 1) // args.minibatches
    plan = []
    for s in range(0, len(order), mb_size):
        pairs = sorted((lengths[r], r) for r in order[s:s + mb_size])          # short answers first
        micros = []
        cur = []
        cur_max = 0
        for length, r in pairs:
            too_big = (len(cur) + 1) * max(cur_max, length) > args.token_budget
            if cur and (too_big or len(cur) == args.max_micro_rows):
                micros.append(cur)
                cur = []
                cur_max = 0
            cur.append(r)
            cur_max = max(cur_max, length)
        micros.append(cur)
        plan.append(micros)
    return plan


def micro_logps(model, batch, micro):
    """Per-token log-probs of the answers of rows `micro`. Returns (lp (m, T), row index tensor, T)."""
    r = torch.tensor(micro, device="cuda")
    seqs, attn, T = trim(batch.seqs[r], batch.attn[r], batch.cmask[r], batch.P)
    return token_logps(model, seqs, attn, T), r, T


@torch.no_grad()
def frozen_logps(model, batch, plan):
    """Log-probs with no gradient for every micro-batch of the plan (same shapes as in training)."""
    out = []
    for micros in plan:
        out.append([micro_logps(model, batch, m)[0] for m in micros])
    return out


def update_policy(model, opt, scaler, params, batch, adv, rows, args):
    """GRPO update on the kept rows. Returns the mean loss, kl, clip fraction and grad norm.
    scaler: fp16 loss scaling (T4). It multiplies the loss before backward so small gradients
    do not underflow in fp16, then divides the (fp32) LoRA gradients back before the optimizer step."""
    lengths = batch.cmask.sum(dim=1).tolist()
    plan = plan_batches(rows, lengths, args)
    model.eval()
    old_lp = frozen_logps(model, batch, plan)                   # policy before this update ("old")
    ref_lp = None
    if args.beta > 0:
        with model.disable_adapter():                           # reference = base model (LoRA off)
            ref_lp = frozen_logps(model, batch, plan)
    model.train()
    sums = {"loss": 0.0, "kl": 0.0, "clip_frac": 0.0, "grad_norm": 0.0}
    n_mb = 0
    for i, micros in enumerate(plan):
        n_tok = 0
        for m in micros:
            for r in m:
                n_tok += lengths[r]                             # answer tokens in this minibatch
        opt.zero_grad(set_to_none=True)
        for j, m in enumerate(micros):
            new_lp, r, T = micro_logps(model, batch, m)         # (m, T) with gradient
            ref = None
            if ref_lp is not None:
                ref = ref_lp[i][j]
            loss, kl, clip = grpo_cuda.grpo_loss(new_lp, old_lp[i][j], ref, batch.cmask[r, :T], adv[r],
                                                 args.clip_eps, args.beta, scale=1.0 / n_tok)
            scaler.scale(loss).backward()                       # CUDA grad -> PyTorch backward
            sums["loss"] += loss.item()
            sums["kl"] += kl.item()
            sums["clip_frac"] += clip.item()
        scaler.unscale_(opt)
        sums["grad_norm"] += torch.nn.utils.clip_grad_norm_(params, args.grad_clip).item()
        scaler.step(opt)                                                        # skips the step if a grad is inf/nan
        scaler.update()
        n_mb += 1
    out = {}
    for k in sums:
        out[k] = sums[k] / n_mb
    return out


def run_eval(model, tok, held_out, step, args, log):
    res = evaluate(model, tok, held_out, args.eval_batch, args.eval_max_new_tokens)
    rows = res.pop("rows")
    with open(os.path.join(os.path.dirname(args.out), f"eval_step{step}.jsonl"), "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    res["step"] = step
    log["evals"].append(res)
    print(f"EVAL step {step}: pass@1 = {res['pass@1']:.4f} ({res['n_passed']}/{res['n']}) "
          f"mean reward {res['mean_reward']:.4f} [{res['seconds']} s]", flush=True)


def save(log, path):
    with open(path + ".tmp", "w") as f:
        json.dump(log, f, indent=1)
    os.replace(path + ".tmp", path)


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    t_start = time.time()

    grpo_cuda.build()
    kernel_check = test_kernels.check_all()                 # stops here if the kernels disagree with PyTorch

    tok, model = load_policy(args.model, args.lora_r, args.lora_alpha, bool(args.grad_ckpt))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
    dtype = half_dtype()
    scaler = torch.amp.GradScaler("cuda", init_scale=4096.0, enabled=(dtype == torch.float16))  # no-op for bf16
    n_lora = sum(p.numel() for p in params)
    print(f"LoRA parameters: {n_lora / 1e6:.1f} M | gen config: temp {model.generation_config.temperature} "
          f"top_p {model.generation_config.top_p} top_k {model.generation_config.top_k} "
          f"rep {model.generation_config.repetition_penalty}", flush=True)

    train, test = load_mbpp()
    held_out = test[:args.n_eval]
    stream = PromptStream(train, args.seed)
    log = {"config": vars(args), "versions": versions(), "gpu": torch.cuda.get_device_name(0), "dtype": str(dtype),
           "sandbox_workers": WORKERS, "lora_params": n_lora, "n_train_prompts": len(train),
           "kernel_check": kernel_check, "steps": [], "evals": []}

    run_eval(model, tok, held_out, 0, args, log)
    save(log, args.out)
    t_train = time.time()
    G = args.group_size
    for step in range(1, args.steps + 1):
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        problems = stream.take(args.prompts_per_step)
        prompts = []
        for p in problems:
            prompts.append(make_prompt(tok, p))
        batch = generate(model, tok, prompts, G, args.max_new_tokens)          # (B*G) answers
        t1 = time.time()

        repeated = []
        for p in problems:
            repeated += [p] * G
        rewards, passed = score_many(batch.texts, repeated)
        t2 = time.time()

        adv = grpo_cuda.group_advantage(torch.tensor(rewards, device="cuda"), G, args.adv_eps)
        rows = kept_rows(rewards, G)
        stats = {"loss": 0.0, "kl": 0.0, "clip_frac": 0.0, "grad_norm": 0.0}
        if rows:
            stats = update_policy(model, opt, scaler, params, batch, adv, rows, args)
        torch.cuda.empty_cache()
        t3 = time.time()

        lengths = batch.cmask.sum(dim=1).float()
        rec = {
            "step": step,
            "mean_reward": sum(rewards) / len(rewards),
            "pass_rate": sum(passed) / len(passed),
            "groups_kept": len(rows) // G,
            "loss": stats["loss"], "kl": stats["kl"], "clip_frac": stats["clip_frac"],
            "grad_norm": stats["grad_norm"], "loss_scale": scaler.get_scale(),
            "answer_tokens_mean": lengths.mean().item(),
            "truncated_frac": (lengths >= args.max_new_tokens).float().mean().item(),
            "gen_steps": batch.cmask.shape[1],                    # decode steps = longest answer
            "gen_s": round(t1 - t0, 1), "reward_s": round(t2 - t1, 1), "train_s": round(t3 - t2, 1),
            "seconds": round(t3 - t0, 1), "elapsed_s": round(time.time() - t_train, 1),
            "peak_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
        }
        log["steps"].append(rec)
        print(f"step {step:3d} | reward {rec['mean_reward']:.3f} | pass {rec['pass_rate']:.3f} | "
              f"kept {rec['groups_kept']:2d}/{args.prompts_per_step} | loss {rec['loss']:+.4f} | "
              f"kl {rec['kl']:.4f} | clip {rec['clip_frac']:.3f} | len {rec['answer_tokens_mean']:.0f} | "
              f"gen {rec['gen_s']}s rew {rec['reward_s']}s train {rec['train_s']}s | {rec['peak_gb']} GB",
              flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            model.save_pretrained(os.path.join(args.ckpt, f"step{step}"))
            run_eval(model, tok, held_out, step, args, log)
        save(log, args.out)

    log["train_seconds"] = round(time.time() - t_train, 1)
    log["total_seconds"] = round(time.time() - t_start, 1)
    save(log, args.out)
    print("DONE", json.dumps({"before": log["evals"][0]["pass@1"], "after": log["evals"][-1]["pass@1"],
                              "train_seconds": log["train_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
