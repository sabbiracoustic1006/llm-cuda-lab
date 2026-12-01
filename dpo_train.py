# Task 4: DPO (Direct Preference Optimization) on a 3B LLM, with our own CUDA kernels.
# This is the first experiment of the DPO paper in small: controlled sentiment on IMDb.
#   1. The start model writes 4 continuations for each review prefix.
#   2. A sentiment classifier scores them. Most positive = chosen, most negative = rejected.
#   3. DPO trains LoRA weights to prefer the chosen answers.
#   4. Test: on new prefixes, how positive are the continuations before and after?
import json
import os
import random
import re
import time

import datasets
import torch
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

import cuda_lib
import lora_layers

MODEL = os.environ.get("MODEL", "Qwen/Qwen2.5-3B-Instruct")
JUDGE = "siebert/sentiment-roberta-large-english"       # the classifier used in the DPO paper
N_TRAIN_PREFIX = int(os.environ.get("N_TRAIN_PREFIX", 600))
N_TEST_PREFIX = int(os.environ.get("N_TEST_PREFIX", 200))
STEPS = int(os.environ.get("STEPS", 300))
EVAL_EVERY = int(os.environ.get("EVAL_EVERY", 50))
BATCH = 4                # pairs per step
BETA = 0.1
LR = 1e-4
NEW_TOKENS = 40
(RANK, ALPHA) = (8, 16)


def prefixes(split, n, seed):
    """The first 10 words of n reviews."""
    rows = datasets.load_dataset("stanfordnlp/imdb", split=split).shuffle(seed=seed).select(range(n))
    out = []
    for text in rows["text"]:
        words = re.sub(r"<br\s*/?>", " ", text).split()
        out.append(" ".join(words[:10]))
    return out


def generate(model, tok, prompts, sample, copies=1):
    """Continuations of the prompts. Returns a list of `copies` texts for each prompt."""
    tok.padding_side = "left"
    out = [[] for _ in prompts]
    for start in range(0, len(prompts), 32):
        part = prompts[start:start + 32]
        enc = tok(part, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            if sample:
                gen = model.generate(**enc, max_new_tokens=NEW_TOKENS, do_sample=True, temperature=1.0, top_k=50,
                                     num_return_sequences=copies)
            else:
                gen = model.generate(**enc, max_new_tokens=NEW_TOKENS, do_sample=False)
        texts = tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        for (i, text) in enumerate(texts):
            out[start + i // copies].append(text)
    return out


def positive_score(judge, judge_tok, texts):
    """Probability that each text is positive, from the sentiment classifier."""
    scores = []
    for start in range(0, len(texts), 64):
        enc = judge_tok(texts[start:start + 64], return_tensors="pt", padding=True, truncation=True, max_length=128).to("cuda")
        with torch.no_grad():
            probs = torch.softmax(judge(**enc).logits.float(), dim=-1)
        scores += probs[:, 1].tolist()                   # label 1 = positive
    return scores


def evaluate(model, tok, judge, judge_tok, test_prefixes):
    """Greedy continuation of each test prefix. Returns the mean positive score and the share above 0.5."""
    conts = generate(model, tok, test_prefixes, sample=False)
    texts = [p + c[0] for (p, c) in zip(test_prefixes, conts)]
    scores = positive_score(judge, judge_tok, texts)
    share = sum(1 for s in scores if s > 0.5) / len(scores)
    return sum(scores) / len(scores), share, texts[:3]


def answer_logprob(model, tok, prefix_list, answer_list):
    """Sum of the token log-probs of each answer, given its prefix. Uses our kernels. Returns [n]."""
    tok.padding_side = "right"
    prefix_lens = [len(tok(p).input_ids) for p in prefix_list]
    enc = tok([p + a for (p, a) in zip(prefix_list, answer_list)], return_tensors="pt", padding=True).to("cuda")
    is_answer = torch.zeros_like(enc.input_ids, dtype=torch.bool)
    for (i, n) in enumerate(prefix_lens):
        is_answer[i, n:] = True
    is_answer &= enc.attention_mask.bool()
    logits = model(**enc).logits[:, :-1]                               # position t predicts token t+1
    (S, T, V) = logits.shape
    tok_logp = cuda_lib.token_logprob(logits.reshape(S * T, V), enc.input_ids[:, 1:].reshape(-1))
    return cuda_lib.sequence_sum(tok_logp.reshape(S, T), is_answer[:, 1:])


def main():
    random.seed(0)
    torch.manual_seed(0)
    cuda_lib.build()
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).cuda().eval()
    judge_tok = AutoTokenizer.from_pretrained(JUDGE)
    judge = AutoModelForSequenceClassification.from_pretrained(JUDGE, torch_dtype=torch.float16).cuda().eval()

    train_prefixes = prefixes("train", N_TRAIN_PREFIX, 0)
    test_prefixes = prefixes("test", N_TEST_PREFIX, 0)

    # 1 + 2: preference pairs from the start model's own samples
    t0 = time.time()
    samples = generate(model, tok, train_prefixes, sample=True, copies=4)
    pairs = []
    for (prefix, conts) in zip(train_prefixes, samples):
        scores = positive_score(judge, judge_tok, [prefix + c for c in conts])
        best = max(range(4), key=lambda i: scores[i])
        worst = min(range(4), key=lambda i: scores[i])
        if scores[best] - scores[worst] >= 0.5:          # keep clear preferences only
            pairs.append({"prefix": prefix, "chosen": conts[best], "rejected": conts[worst]})
    print(f"{len(pairs)} preference pairs from {len(train_prefixes)} prefixes ({time.time() - t0:.0f} s)", flush=True)

    # log-probs of the frozen start model: constants in the loss
    with torch.no_grad():
        for start in range(0, len(pairs), 16):
            part = pairs[start:start + 16]
            pre = [p["prefix"] for p in part]
            ref_w = answer_logprob(model, tok, pre, [p["chosen"] for p in part])
            ref_l = answer_logprob(model, tok, pre, [p["rejected"] for p in part])
            for (p, a, b) in zip(part, ref_w.tolist(), ref_l.tolist()):
                (p["ref_w"], p["ref_l"]) = (a, b)

    (score, share, examples) = evaluate(model, tok, judge, judge_tok, test_prefixes)
    evals = [{"step": 0, "positive_score": round(score, 4), "positive_share": round(share, 4)}]
    examples_before = examples
    print("eval", evals[-1], flush=True)

    # 3: DPO training of the LoRA weights
    params = lora_layers.add_lora(model, ("q_proj", "v_proj"), RANK, ALPHA)
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    log = []
    t_start = time.time()
    for step in range(STEPS):
        part = [pairs[(step * BATCH + i) % len(pairs)] for i in range(BATCH)]
        pre = [p["prefix"] for p in part]
        logp = answer_logprob(model, tok, pre + pre, [p["chosen"] for p in part] + [p["rejected"] for p in part])
        ref_w = torch.tensor([p["ref_w"] for p in part], dtype=torch.float32, device="cuda")
        ref_l = torch.tensor([p["ref_l"] for p in part], dtype=torch.float32, device="cuda")
        loss = cuda_lib.dpo_loss(logp[:BATCH], logp[BATCH:], ref_w, ref_l, BETA).mean()      # our kernel
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        log.append({"step": step + 1, "loss": round(loss.item(), 4)})
        if (step + 1) % EVAL_EVERY == 0:
            (score, share, examples) = evaluate(model, tok, judge, judge_tok, test_prefixes)
            evals.append({"step": step + 1, "positive_score": round(score, 4), "positive_share": round(share, 4)})
            recent = sum(x["loss"] for x in log[-EVAL_EVERY:]) / EVAL_EVERY
            print(f"step {step + 1}/{STEPS} loss {recent:.4f} eval {evals[-1]} ({(time.time() - t_start) / (step + 1):.2f} s/step)", flush=True)

    result = {
        "model": MODEL, "judge": JUDGE, "gpu": torch.cuda.get_device_name(0),
        "benchmark": "IMDb controlled sentiment (as in the DPO paper, small)",
        "train_prefixes": len(train_prefixes), "pairs": len(pairs), "test_prefixes": len(test_prefixes),
        "steps": STEPS, "batch_pairs": BATCH, "beta": BETA, "lr": LR, "new_tokens": NEW_TOKENS,
        "lora": {"rank": RANK, "alpha": ALPHA, "targets": ["q_proj", "v_proj"]},
        "train_minutes": round((time.time() - t_start) / 60, 1),
        "evals": evals, "loss_log": log, "examples_before": examples_before, "examples_after": examples,
    }
    os.makedirs("results", exist_ok=True)
    json.dump(result, open("results/dpo.json", "w"), indent=1)
    print("RESULT", json.dumps({k: v for (k, v) in result.items() if k not in ("loss_log", "examples_before", "examples_after")}), flush=True)
    print("BEFORE:", examples_before)
    print("AFTER:", examples)


if __name__ == "__main__":
    main()
