# Training curve: mean reward and pass rate per GRPO step (raw + moving average), and held-out pass@1.
# Usage: python plot_curve.py results/grpo_coding.json results/grpo_curve
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEAL = "#0f766e"
AMBER = "#b45309"
INK = "#1f2937"
MUTED = "#6b7280"
GRID = "#e5e7eb"


def moving_average(values, window):
    """Mean of the last `window` values (fewer at the start)."""
    out = []
    for i in range(len(values)):
        start = max(0, i - window + 1)
        part = values[start:i + 1]
        out.append(sum(part) / len(part))
    return out


def style(ax, title, ylabel):
    ax.set_title(title, fontsize=15, color=INK, loc="left", pad=12)
    ax.set_xlabel("training step", fontsize=13, color=INK)
    ax.set_ylabel(ylabel, fontsize=13, color=INK)
    ax.tick_params(labelsize=12, colors=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def plot(log, out_prefix, window=10):
    steps = [r["step"] for r in log["steps"]]
    reward = [r["mean_reward"] for r in log["steps"]]
    passed = [r["pass_rate"] for r in log["steps"]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [2.2, 1]})
    fig.patch.set_facecolor("white")

    # left: training answers (sampled at temperature 1, 8 per prompt)
    ax1.plot(steps, reward, color=TEAL, alpha=0.25, linewidth=1.2)
    ax1.plot(steps, passed, color=AMBER, alpha=0.25, linewidth=1.2)
    r_avg = moving_average(reward, window)
    p_avg = moving_average(passed, window)
    ax1.plot(steps, r_avg, color=TEAL, linewidth=2.6, label=f"mean reward (fraction of tests passed), {window}-step avg")
    ax1.plot(steps, p_avg, color=AMBER, linewidth=2.6, label=f"pass rate (all tests passed), {window}-step avg")
    ax1.text(steps[-1] + 1, r_avg[-1], f"{r_avg[-1]:.2f}", color=INK, fontsize=12, va="center")
    ax1.text(steps[-1] + 1, p_avg[-1], f"{p_avg[-1]:.2f}", color=INK, fontsize=12, va="center")
    epoch = log["n_train_prompts"] / log["config"]["prompts_per_step"]      # steps per pass over the RL prompts
    if epoch < steps[-1]:
        ax1.axvline(epoch, color=MUTED, linestyle="--", linewidth=1)
        ax1.text(epoch + 0.8, ax1.get_ylim()[1], "2nd pass over the training prompts", color=MUTED,
                 fontsize=11, va="top")
    style(ax1, "GRPO training: sampled answers", "score")
    ax1.legend(loc="lower right", fontsize=11, frameon=False)
    ax1.set_xlim(0, steps[-1] + 6)

    # right: held-out MBPP test problems, greedy decoding
    evals = log["held_out"]["all_evals"] if "held_out" in log else log["evals"]
    ev_steps = [e["step"] for e in evals]
    ev_pass = [100 * e["pass@1"] for e in evals]
    ax2.plot(ev_steps, ev_pass, color=TEAL, linewidth=2.4, marker="o", markersize=9,
             markeredgecolor="white", markeredgewidth=2)
    for s, v in zip(ev_steps, ev_pass):
        ax2.annotate(f"{v:.1f}", (s, v), textcoords="offset points", xytext=(0, 11), ha="center",
                     fontsize=12, color=INK)
    n = evals[0]["n"]
    style(ax2, f"Held-out MBPP test (n={n})", "pass@1 (%), greedy")
    mid = (min(ev_pass) + max(ev_pass)) / 2
    half = max(10, (max(ev_pass) - min(ev_pass)) / 2 + 4)     # at least a 20-point window: no zoomed-in drama
    ax2.set_ylim(mid - half, mid + half)
    ax2.set_xlim(-5, ev_steps[-1] + 5)

    fig.tight_layout()
    fig.savefig(out_prefix + ".png", dpi=160, facecolor="white")
    fig.savefig(out_prefix + ".svg", facecolor="white")
    print("saved", out_prefix + ".png", out_prefix + ".svg")


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "results/grpo_coding.json"
    out = sys.argv[2] if len(sys.argv) > 2 else "results/grpo_curve"
    plot(json.load(open(src)), out)
