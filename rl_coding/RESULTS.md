# GRPO on coding problems, with the GRPO math in our own CUDA kernels

Qwen2.5-3B-Instruct + LoRA, trained with GRPO to write Python functions that pass unit tests
(MBPP). The model forward/backward is PyTorch; the GRPO-specific math (group-relative advantage,
clipped policy-gradient loss + KL, and the loss gradient) is our CUDA code in `kernels/grpo.cu`.

**Result (one run, seed 0, no tuning):** held-out MBPP pass@1 went from **53.4% (267/500) to 58.8%
(294/500), +5.4 points**, after 80 GRPO steps (1.6 h of training on one Colab **T4**). Paired on the
same 500 problems: 46 fixed, 19 broken, exact McNemar p = 0.001. The training reward (10-step mean)
went from 0.655 to 0.796 (pass rate of sampled answers 0.58 to 0.72).

![curve](results/grpo_curve.png)

## What the CUDA kernels compute (`kernels/grpo.cu`)

**Kernel 1, `group_advantage_kernel`** (one thread per group of G answers to the same prompt):

- mean_g = (1/G) Σ_j r_j
- std_g = sqrt((1/G) Σ_j (r_j − mean_g)²)
- A_i = (r_i − mean_g) / (std_g + ε), ε = 1e-4

An answer gets a positive advantage when it beats its own group's average. No value network.

**Kernel 2, `grpo_loss_kernel`** (one thread per answer token; `N` answers × `T` tokens, mask = 0 on padding):

- ratio = exp(logp_new − logp_old)
- pg = −min(ratio · A, clip(ratio, 1−ε_c, 1+ε_c) · A), ε_c = 0.2
- kl = exp(logp_ref − logp_new) − (logp_ref − logp_new) − 1 (the "k3" estimator, always ≥ 0)
- loss = (1 / #answer tokens) · Σ_tokens mask · (pg + β · kl), β = 0.04
- gradient w.r.t. logp_new, written out by hand:
  - d pg / d logp_new = −A · ratio if the unclipped term is the smaller one, else 0 (clipped: no gradient)
  - d kl / d logp_new = 1 − exp(logp_ref − logp_new)

The kernel writes the per-token gradient (scaled by 1/#tokens) and accumulates the loss, mean KL and
clip fraction with `atomicAdd`. It is wrapped in `torch.autograd.Function` (`grpo_cuda.GRPOLoss`):
`forward` launches the kernel and saves the gradient; `backward` only multiplies it by the incoming
gradient, so PyTorch then backpropagates through `log_softmax`, the LM head, the 36 layers and LoRA.

**Check against plain PyTorch** (`test_kernels.py`, run at the start of every training run; random
inputs, 20% padding, ratios moved far enough that ~31% of tokens hit the clipped branch):
advantage max abs error 6e-7; loss abs error 3e-8 and gradient max abs error 6e-11 (gradients are
~1e-4 in size because of the 1/#tokens scale), for both β = 0 and β = 0.04; 31% of tokens clipped.

## What runs where

| Part | Where |
|---|---|
| group-relative advantage (mean/std per group) | **CUDA kernel 1** |
| clipped PG loss + KL, and d loss / d logp_new | **CUDA kernel 2** (+ autograd.Function) |
| model forward/backward, log_softmax, LoRA (`peft`), AdamW, fp16 loss scaling | PyTorch |
| sampling (batched `generate`, KV cache) | PyTorch / HF transformers |
| running the generated code | Python subprocesses on the VM CPU (sandbox) |

Kernels are built with `nvcc -O3 -shared -Xcompiler -fPIC` and called through ctypes with
`tensor.data_ptr()` (PyTorch owns the memory, default stream), same pattern as `cuda_lib.py`.

## Setup

| | |
|---|---|
| Model | `Qwen/Qwen2.5-3B-Instruct` (the fixed choice; the Coder variant would start higher and leave less room to learn) |
| GPU | **Tesla T4 16 GB** on Colab (L4 was refused for 15 min: "allocation refused"; the T4 fallback was the agreed rule). fp16 weights (T4 has no native bf16), fp32 LoRA weights, dynamic loss scaling |
| RL prompts | MBPP "full" train + validation + prompt splits: 474 problems (all prompts ≤ 287 tokens) |
| Held-out eval | MBPP test split, all 500 problems (task ids 11-510), never used in training; greedy decoding, ≤ 512 new tokens, pass@1 = all 3 asserts pass |
| Prompt | task text + **one** of the 3 asserts (shows the function name and call); "Reply with only the code, in one python block." Chat template, default system prompt |
| Reward | fraction of the 3 asserts that pass (0, 1/3, 2/3, 1). Hard-coding the visible assert earns only 1/3. No other shaping |
| GRPO | 12 prompts × G = 8 answers = 96 answers per step, 80 steps; temperature 1.0, no top-p/top-k/repetition penalty (so the sampled distribution is the one we compute log-probs for); ≤ 256 new tokens while training |
| Update | groups where all 8 rewards are equal are dropped (A = 0, no signal); 2 AdamW steps per generation round (the 2nd one is off-policy, so the ratio/clip matter); old log-probs from a no-grad pass of the current policy; reference = the same model with LoRA switched off |
| LoRA | rank 16, alpha 32, dropout 0, on q,k,v,o,gate,up,down of all 36 layers: 29.9 M trainable parameters (~1% of 3.09 B) |
| Optimizer | AdamW lr 3e-5, betas (0.9, 0.99), no weight decay, constant lr, grad-norm clip 1.0 |
| Memory/speed | gradient checkpointing; micro-batches built from length-sorted answers with rows × longest answer ≤ 2048 tokens; `logits_to_keep` so the LM head only runs on answer positions; expandable CUDA segments |
| Sandbox | each program in its own subprocess: fresh temp dir, `python -I`, stdin closed, minimal env; inside the process: CPU-time limit 2 s, address space 2 GB, output file 1 MB (soft = hard limits), then `setuid(nobody)`; 6 s wall-clock kill of the whole process group; result line tagged with a random secret so code cannot print a fake score; 4 programs at a time (the VM has 2 cores) |
| Seed | 0 (one run, no seed or problem selection) |

## Numbers

**Held-out MBPP test, all 500 problems, greedy, pass@1:**

| | step 0 (before) | step 40 | step 80 (after) |
|---|---|---|---|
| pass@1 | 53.4% (267) | 55.4% (277) | **58.8% (294)** |
| mean reward (fraction of asserts passed) | 0.609 | 0.634 | 0.655 |
| paired vs step 0: fixed / broken | | 30 / 20 (p = 0.20) | 46 / 19 (p = 0.0011) |

- One pass@1 number on n = 500 has a standard error of about ±2.2 points; the paired test (same
  problems before and after, exact McNemar on the 65 problems that changed) is the better check.
  The step-40 gain alone was not significant; the step-80 gain is, for this one run.
- Re-check: the saved step-80 adapter was evaluated again in a fresh process with
  `python eval_mbpp.py --adapter ckpt/step80`, giving the same **294/500 = 58.8%**.
- Where the gain comes from: only 3 of the 46 fixes are MBPP's fixed regex output strings
  ("Found a match!" / "Not matched!", which 8 training prompts also use). On the other 491 problems the
  pass count went 262 to 286 (+4.9 points). Most fixes are logic fixes (examples below).
- No visible change in style: mean answer length 183 to 189 characters (training answers 53 to 55 tokens);
  every answer before and after has a code block.
- Hard-coding check: answers that contain an `assert` or the visible test's input literally: 1 before,
  2 after; both "after" ones are genuine solutions (the input is just "February"). No hard-coded
  outputs found by this simple check.

**Training curve** (sampled answers at temperature 1 on the *training* prompts; `results/grpo_curve.png`):

- mean reward: first 10 steps 0.655, last 10 steps 0.796 (+0.14); pass rate 0.582 to 0.717.
- one pass over the 474 training prompts takes 39.5 steps, so steps 41-80 revisit prompts. The late
  rise of the training curve is partly "seen before"; the held-out numbers above are the honest measure.
- per-step values are noisy (each step draws 12 different prompts of very different difficulty), so
  the plot shows a 10-step moving average over the raw values.

**Other run stats:** KL to the base model, mean of the last 10 steps 0.034 per token (one-step max 0.18);
clipped tokens 0.08% (only the second minibatch of each round is off-policy, by one step); groups kept
5.3 of 12 per step (the other 56% had 8 equal rewards: all right or all wrong, no signal); fp16 loss
scale stayed at 4096 (no skipped steps); grad norm mean 0.58; peak GPU memory 11.2 of 15 GB.

**Time (Tesla T4, fp16):**

- whole run 6,627 s (1.84 h): model load, kernel check, 3 held-out evals (259 s, 259 s, 315 s), 80 steps.
- one training step, mean of 80: **72 s = sampling 41.7 s + sandbox 4.7 s + GRPO update 25.6 s**.
- sampling is the bottleneck on the T4 (`bench_generate.py`, batch 128): prefill 10.1 s, then
  222 ms per decode step with LoRA (170 ms with LoRA switched off). Answers average ~50 tokens, but
  a batch runs until its longest answer: mean 187 decode steps per round, 17 of 80 rounds hit the 256 cap.
- **compute:** the T4 session ran about 2.8 h for everything (3 smoke runs, the benchmark, the full run).

## Examples (held-out problems, greedy, before vs after)

Prompt = task text + the first assert. Full answers for all 500 problems: `results/eval_step0.jsonl`
and `results/eval_step80.jsonl`.

**MBPP 19.** "Write a function to find whether a given array of integers contains any duplicate element."
Visible test: `assert test_duplicate(([1,2,3,4,5]))==False`. Before: 0/3 asserts. After: 3/3.

```python
# before: answers "all unique?" -- the opposite question
def test_duplicate(arr):
    return len(arr) == len(set(arr))

# after
def test_duplicate(arr):
    return len(arr) != len(set(arr))
```

**MBPP 91.** "Write a function to check if a substring is present in a given list of string values."
Visible test: `assert find_substring(["red", "black", "white", "green", "orange"],"ack")==True`. Before 1/3, after 3/3.

```python
# before: checks whether the substring is one of the list items
def find_substring(string_list, substring):
    return substring in string_list

# after: checks inside every string
def find_substring(string_list, substring):
    for string in string_list:
        if substring in string:
            return True
    return False
```

**MBPP 16** (a benchmark-convention fix, not a logic fix). "Write a function to find sequences of
lowercase letters joined with an underscore." Visible test expects `'Found a match!'`; the hidden tests
expect `'Not matched!'` for a miss, a string the prompt never shows. Before 1/3, after 3/3: the model
learned MBPP's habit (`'Not matched!'`, anchored `^...$` pattern) from similar training prompts.

```python
# before                                   # after
pattern = '[a-z]+_[a-z]+'                  pattern = r"^[a-z]+_[a-z]+$"
if re.search(pattern, text):               if re.match(pattern, text):
    return 'Found a match!'                    return 'Found a match!'
else:                                      else:
    return 'No match!'                         return 'Not matched!'
```

**A problem RL broke, MBPP 53.** "Check whether the first and last characters of a given string are
equal or not." Visible test: `check_Equality("abcda") == "Equal"`. Before 3/3, after 1/3: the new
answer covers only the case the visible test shows and returns `None` instead of `"Not Equal"`.

```python
# before                                                  # after
return "Equal" if s[0] == s[-1] else "Not Equal"          if s[0] == s[-1]:
                                                              return "Equal"
```

## What did not work / what I had to fix

1. **No L4.** `colab new --gpu L4` was refused 30 times in 15 minutes ("allocation refused
   (precondition failed)"). Fell back to a **T4** as agreed: fp16 instead of bf16 (so dynamic loss
   scaling), 2 CPU cores for the sandbox, roughly 3x slower sampling than planned. Cut the batch from
   16 to 12 prompts per step to keep the run under 2 hours.
2. **peft would not build LoRA layers**: Colab's preinstalled `torchao 0.10.0` is "incompatible" with
   peft 0.21.2. Fixed by `pip uninstall torchao` on the VM.
3. **Memory and allocator thrash.** float32 log-softmax over the 151,936-token vocabulary is ~1 GB per
   8 answers × 213 tokens. The first version gave an out-of-memory warning, and sampling in the next step
   took 2x longer (cached blocks from the update). Fixed with length-sorted micro-batches (rows × longest
   answer ≤ 2048 tokens), `logits_to_keep` (LM head only on answer positions), `empty_cache()` after
   each update and expandable CUDA segments.
4. **Held-out eval out of memory at step 0**: one MBPP test prompt has 1,783 tokens (a huge assert
   literal), and left padding turned a batch of 64 into a 64 × 1,783 prefill. Fixed with length-sorted eval
   batches under a token budget; all 500 problems kept.
5. **Sampling tail**: ~0.5% of temperature-1 answers ramble to the token cap and hold up the whole batch
   (a batch decodes until its longest answer). Cut the training cap from 384 to 256 tokens.
   Batch 256 generation does not fit on the T4 (prefill out of memory), so batch 128 is the maximum.
6. **Colab CLI**: `colab exec` often hangs while both VM cores are busy; `colab download` of the log
   file works, so monitoring used that.

Not tried (time): a second seed, any learning-rate or β search, vLLM for faster sampling, merging the
LoRA weights for sampling (it would remove the 30% LoRA overhead per decode step).

## Caveats (read before publishing)

- **One run, one seed, no tuning.** The +5.4 points is significant *within* this run (paired p = 0.001),
  but RL run-to-run variance was not measured. A second seed costs ~1.9 h on a T4 (~2.4 units).
- **T4, not L4.** All times are T4 times (fp16). An L4 would be faster (bf16, faster matmuls); not measured.
- **Not comparable with published MBPP scores.** The prompt shows 1 of the 3 asserts (the usual MBPP
  prompt shows all 3), with my own wording and answer extraction.
- **Contamination.** MBPP is public; Qwen2.5 has likely seen it. That shifts the absolute level (both
  before and after); it does not explain a change caused by training.
- **The training curve is measured on training prompts**, and the second half revisits them. Only the
  held-out column shows generalization.
- **Part of the gain is benchmark habits** (3 of 46 fixes are MBPP's fixed output strings), and RL also
  broke 19 problems (MBPP 53: covers only the visible test's case).
- **Sandbox** = resource limits + `nobody` user + temp dir + timeouts, all on the Colab VM. It is not a
  container: the network is not blocked and the kernel is shared. Fine for MBPP code from a 3B model;
  not a defence against adversarial code.
- **Scope of the CUDA part:** the GRPO math only (advantage, clipped loss + KL, gradient w.r.t.
  log-probs). log_softmax, LoRA, the model and AdamW are PyTorch. The kernel sums with `atomicAdd`, so
  the last bits of the loss value vary from run to run (~1e-7).
- **Two choices that differ from textbook GRPO (DeepSeekMath):** the loss is a token-level mean over the
  minibatch (DAPO style), not a per-answer mean; and groups with all-equal rewards are dropped, so their
  KL term is skipped in that step.

## Files

- `kernels/grpo.cu`: the two CUDA kernels + `extern "C"` launchers
- `grpo_cuda.py`: nvcc build, ctypes calls, `GRPOLoss` autograd.Function, plain PyTorch references
- `test_kernels.py`: kernel vs PyTorch check (values and gradients)
- `sandbox.py`: the code runner (limits, parallel workers); `python sandbox.py` runs its self-test
- `mbpp_data.py`: data split + prompt; `policy.py`: model, LoRA, batched sampling, per-token log-probs
- `train_grpo.py`: the GRPO loop; `eval_mbpp.py`: held-out pass@1 (also standalone with `--adapter`)
- `bench_generate.py`: decode-speed benchmark; `plot_curve.py`, `analyze.py`, `finalize.py`: results
- `results/grpo_coding.json`, `results/grpo_curve.png` / `.svg`, `results/eval_step*.jsonl` (every held-out answer),
  `results/train_log.json` (raw log), `results/train_stdout.log`, `results/eval_standalone_step80.json`
- `ckpt/step80/`: the trained LoRA adapter (115 MB; load with `PeftModel.from_pretrained(base, "ckpt/step80")`)
- `sync.sh`, `job.sh`: copy code to / run jobs in the Colab session `rl`
