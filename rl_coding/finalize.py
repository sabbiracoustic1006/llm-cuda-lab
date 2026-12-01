# Builds results/grpo_coding.json from the training log and the compute-unit readings of `colab usage`.
# Usage: python finalize.py results/train_log.json UNITS_BEFORE UNITS_AFTER SESSION_HOURS RATE_PER_HOUR [out.json]
# The balance is shared with other Colab sessions of the account, so we also store this session's
# own cost: hours the session "rl" was up x its rate.
import json
import sys


def main():
    log = json.load(open(sys.argv[1]))
    before_units = float(sys.argv[2])
    after_units = float(sys.argv[3])
    hours = float(sys.argv[4])
    rate = float(sys.argv[5])
    out = sys.argv[6] if len(sys.argv) > 6 else "results/grpo_coding.json"
    first = log["evals"][0]
    last = log["evals"][-1]
    result = {
        "task": "GRPO with LoRA on MBPP coding problems; GRPO advantage + clipped loss/gradient in our CUDA kernels",
        "model": log["config"]["model"],
        "gpu": log["gpu"],
        "versions": log["versions"],
        "config": log["config"],
        "lora_params": log["lora_params"],
        "n_train_prompts": log["n_train_prompts"],
        "sandbox_workers": log["sandbox_workers"],
        "kernel_check": log["kernel_check"],
        "held_out": {
            "benchmark": "MBPP test split (task ids 11-510), first n problems, greedy decoding, pass@1",
            "before": {"step": first["step"], "n": first["n"], "pass@1": first["pass@1"],
                       "n_passed": first["n_passed"], "mean_reward": first["mean_reward"]},
            "after": {"step": last["step"], "n": last["n"], "pass@1": last["pass@1"],
                      "n_passed": last["n_passed"], "mean_reward": last["mean_reward"]},
            "all_evals": log["evals"],
        },
        "steps": log["steps"],
        "train_seconds": log.get("train_seconds"),
        "total_seconds": log.get("total_seconds"),
        "compute_units": {
            "balance_before": before_units, "balance_after": after_units,
            "balance_drop_all_sessions": round(before_units - after_units, 2),
            "rl_session_hours": hours, "rl_session_rate_per_hour": rate,
            "rl_session_units_estimate": round(hours * rate, 2),
            "note": "balance is shared with the other sessions of the account; the rl session estimate covers "
                    "smoke runs, benchmark and the full run, up to the time of the after reading",
        },
    }
    json.dump(result, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
