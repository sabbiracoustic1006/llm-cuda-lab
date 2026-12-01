# Summary numbers for RESULTS.md: curve start vs end, paired before/after test, time split, examples.
# Usage: python analyze.py results/grpo_coding.json results/eval_step0.jsonl results/eval_step80.jsonl
import json
import math
import sys


def mean(xs):
    return sum(xs) / len(xs)


def read_jsonl(path):
    rows = {}
    for line in open(path):
        r = json.loads(line)
        rows[r["task_id"]] = r
    return rows


def binom_two_sided(k, n):
    """Exact two-sided sign test (McNemar on the discordant pairs): P(X <= min(k, n-k)) * 2, X ~ Bin(n, 1/2)."""
    small = min(k, n - k)
    tail = 0.0
    for i in range(small + 1):
        tail += math.comb(n, i)
    return min(1.0, 2 * tail / 2 ** n)


def main():
    res = json.load(open(sys.argv[1]))
    before = read_jsonl(sys.argv[2])
    after = read_jsonl(sys.argv[3])
    steps = res["steps"]

    print("== training curve (sampled answers on training prompts, temperature 1) ==")
    k = 10
    for name in ("mean_reward", "pass_rate"):
        first = mean([s[name] for s in steps[:k]])
        last = mean([s[name] for s in steps[-k:]])
        print(f"{name}: first {k} steps {first:.3f} -> last {k} steps {last:.3f} (change {last - first:+.3f})")
    print(f"answer length: first {k} {mean([s['answer_tokens_mean'] for s in steps[:k]]):.0f} tokens -> "
          f"last {k} {mean([s['answer_tokens_mean'] for s in steps[-k:]]):.0f}")
    print(f"kl last {k}: {mean([s['kl'] for s in steps[-k:]]):.4f} | clip frac mean: {mean([s['clip_frac'] for s in steps]):.4f}")
    print(f"groups kept per step: {mean([s['groups_kept'] for s in steps]):.1f} of {res['config']['prompts_per_step']}")

    print("== time per step (s) ==")
    for name in ("gen_s", "reward_s", "train_s", "seconds"):
        print(f"{name}: {mean([s[name] for s in steps]):.1f}")

    print("== held-out (paired, same problems) ==")
    ids = sorted(before)
    b_pass = sum(1 for i in ids if before[i]["passed"])
    a_pass = sum(1 for i in ids if after[i]["passed"])
    gained = [i for i in ids if after[i]["passed"] and not before[i]["passed"]]
    lost = [i for i in ids if before[i]["passed"] and not after[i]["passed"]]
    n = len(ids)
    print(f"n = {n}: before {b_pass} ({100 * b_pass / n:.1f}%), after {a_pass} ({100 * a_pass / n:.1f}%)")
    print(f"discordant: fixed {len(gained)}, broken {len(lost)}; exact McNemar p = {binom_two_sided(len(gained), len(gained) + len(lost)):.4f}")
    se = math.sqrt((b_pass / n) * (1 - b_pass / n) / n)
    print(f"one-run standard error of a pass@1 on n={n}: {100 * se:.1f} points")
    b_len = mean([len(before[i]["answer"]) for i in ids])
    a_len = mean([len(after[i]["answer"]) for i in ids])
    print(f"mean answer length (characters): before {b_len:.0f}, after {a_len:.0f}")
    no_block_b = sum(1 for i in ids if "```" not in before[i]["answer"])
    no_block_a = sum(1 for i in ids if "```" not in after[i]["answer"])
    print(f"answers without a code block: before {no_block_b}, after {no_block_a}")
    part_b = sum(1 for i in ids if 0 < before[i]["reward"] < 1)
    part_a = sum(1 for i in ids if 0 < after[i]["reward"] < 1)
    print(f"partial credit answers (some asserts pass): before {part_b}, after {part_a}")
    print("fixed task ids:", gained[:40])
    print("broken task ids:", lost[:40])


if __name__ == "__main__":
    main()
