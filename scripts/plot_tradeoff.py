"""Trade-off figure: answer F1 and gold-evidence retention vs context tokens (results/figures/tradeoff.png).

Usage: uv run python -m scripts.plot_tradeoff
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = Path("results")
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
PRUNER, TOPK, FULL = "#257de0", "#f47230", "#8c8c8c"


def load(name):
    return json.loads((R / f"{name}_summary.json").read_text(encoding="utf-8"))


full, topk = load("sprint1_full_context"), load("sprint1_top_k")
pr = [load(f"sprint1_pruner_b{b}") for b in (256, 384, 512)]

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=200)
panels = [("f1", "Answer F1", "Answer quality"),
          ("evidence_recall_context", "Gold evidence kept in context", "Evidence retention")]
for ax, (key, ylabel, title) in zip(axes, panels):
    xs = [p["avg_context_tokens"] for p in pr]
    ys = [p[key] for p in pr]
    ax.plot(xs, ys, color=PRUNER, lw=2, zorder=2)
    ax.scatter(xs, ys, s=70, color=PRUNER, edgecolor="white", linewidth=2, zorder=3, label="Provenance pruner (ours)")
    for i, (p, x, y) in enumerate(zip(pr, xs, ys)):
        off, ha = ((10, -3), "left") if i == 0 else ((0, 9), "center")   # first label beside the point, clear of the line
        ax.annotate(f"budget {p['config']['token_budget']}" if i == 0 else f"{p['config']['token_budget']}", (x, y),
                    textcoords="offset points", xytext=off, ha=ha, fontsize=8, color=MUTED)
    ax.scatter([topk["avg_context_tokens"]], [topk[key]], s=70, marker="s", color=TOPK, edgecolor="white",
               linewidth=2, zorder=3, label="Top-k reranking (3 passages)")
    ax.scatter([full["avg_context_tokens"]], [full[key]], s=70, marker="D", color=FULL, edgecolor="white",
               linewidth=2, zorder=3, label="Full context (no pruning)")
    ax.set_xscale("log")
    ax.set_xticks([250, 500, 1000, 2500])
    ax.set_xticklabels(["250", "500", "1,000", "2,500"])
    ax.minorticks_off()
    ax.set_xlabel("Context tokens sent to the LLM (log scale)", color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.set_title(title, loc="left", color=TEXT, fontsize=11, fontweight="bold")
    if key == "evidence_recall_context":
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    lo, hi = min(ys + [topk[key], full[key]]), max(ys + [topk[key], full[key]])
    ax.set_ylim(lo - (hi - lo) * 0.25, hi + (hi - lo) * 0.3)

h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9, labelcolor=TEXT)
fig.suptitle("Provenance-preserving pruning: accuracy and evidence vs context size (HotpotQA, 100 questions, Qwen2.5-3B)",
             x=0.01, ha="left", fontsize=10, color=MUTED)
fig.tight_layout(rect=(0, 0.08, 1, 0.95))
out = R / "figures" / "tradeoff.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, facecolor="white")
print("saved", out)
