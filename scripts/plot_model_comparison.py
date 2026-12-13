"""Plot the two-model comparison from results/model_comparison.json.

Usage:
    python3 scripts/plot_model_comparison.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent.parent


def main():
    with open(BASE / "results" / "model_comparison.json",
              encoding="utf-8") as f:
        models = json.load(f)["models"]
    labels = [m["model"].split("/")[-1] for m in models]
    x = np.arange(len(labels))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    acc = ax.bar(x - w / 2, [m["baseline_accuracy"] for m in models], w,
                 label="Baseline accuracy (n=8 pairs)", color="#2e6f8e")
    flip = ax.bar(x + w / 2, [m["position_flip_rate"] for m in models], w,
                  label="Position flip rate", color="#c0392b")
    ax.bar_label(acc, fmt="%.3f", padding=3, fontsize=10)
    ax.bar_label(flip, fmt="%.3f", padding=3, fontsize=10)
    ax.axhline(0.5, color="#888888", linestyle="--", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Rate")
    ax.set_title("Judge model comparison, same 8 pairs, both orders")
    ax.legend(frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = BASE / "figures" / "model_comparison.png"
    fig.savefig(out, dpi=150)
    print("Saved", out)


if __name__ == "__main__":
    main()
