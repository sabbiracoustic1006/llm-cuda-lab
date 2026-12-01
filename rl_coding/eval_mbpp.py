# Held-out evaluation: greedy decoding, one answer per MBPP test problem, pass@1 = all 3 asserts pass.
# Standalone use:  python eval_mbpp.py [--adapter ckpt/final] [--n 500]
import argparse
import json
import time

from mbpp_data import load_mbpp, make_prompt
from policy import generate
from sandbox import score_many


def length_batches(lengths, batch_size, token_budget):
    """Sort prompts by length; a batch holds at most batch_size prompts and
    batch rows * longest prompt <= token_budget (one test prompt has 1,783 tokens)."""
    pairs = sorted((lengths[i], i) for i in range(len(lengths)))
    batches = []
    cur = []
    for length, i in pairs:
        if cur and ((len(cur) + 1) * length > token_budget or len(cur) == batch_size):
            batches.append(cur)
            cur = []
        cur.append(i)
    batches.append(cur)
    return batches


def evaluate(model, tok, problems, batch_size=64, max_new_tokens=512, token_budget=12800):
    prompts = []
    lengths = []
    for p in problems:
        prompts.append(make_prompt(tok, p))
        lengths.append(len(tok(prompts[-1]).input_ids))
    t0 = time.time()
    texts = [None] * len(prompts)
    for idx in length_batches(lengths, batch_size, token_budget):
        b = generate(model, tok, [prompts[i] for i in idx], 1, max_new_tokens, greedy=True)
        for i, t in zip(idx, b.texts):
            texts[i] = t
    gen_s = time.time() - t0
    rewards, passed = score_many(texts, problems)
    rows = []
    for p, t, r, ok in zip(problems, texts, rewards, passed):
        rows.append({"task_id": p["task_id"], "passed": ok, "reward": r, "answer": t})
    return {
        "n": len(problems),
        "pass@1": sum(passed) / len(passed),
        "n_passed": sum(passed),
        "mean_reward": sum(rewards) / len(rewards),
        "gen_seconds": round(gen_s, 1),
        "seconds": round(time.time() - t0, 1),
        "rows": rows,
    }


if __name__ == "__main__":
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--out", default="results/eval_standalone.json")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    from policy import half_dtype
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=half_dtype()).cuda()
    gen = model.generation_config
    gen.temperature, gen.top_p, gen.top_k, gen.repetition_penalty = 1.0, 1.0, 0, 1.0
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    _, test = load_mbpp()
    res = evaluate(model, tok, test[:args.n])
    print(f"pass@1 = {res['pass@1']:.4f} ({res['n_passed']}/{res['n']}) in {res['seconds']} s")
    json.dump({"adapter": args.adapter, **res}, open(args.out, "w"), indent=1)
