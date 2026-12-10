"""Plot evaluation figures from results/results.json.

Run: python3 figures/make_plots.py
Outputs: figures/accuracy_vs_flip.png, figures/bias_probes.png,
         figures/margins.png (needs results/verdicts.json, optional)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.edgecolor": "#555555",
        "axes.labelcolor": "#222222",
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

ACC_COLOR = "#2e6f8e"
FLIP_COLOR = "#c0392b"
GOOD_COLOR = "#2e8b57"


def load_results():
    with open(ROOT / "results" / "results.json", encoding="utf-8") as f:
        return json.load(f)


def plot_accuracy_vs_flip(res):
    """Grouped bars: accuracy and flip rate for each method."""
    methods = [
        ("Baseline", res["baseline"]["accuracy"], res["baseline"]["flip_rate"]),
        (
            "Swap-consistency",
            res["swap_consistency"]["accuracy_with_ties"],
            res["swap_consistency"]["flip_rate"],
        ),
        (
            "Length control",
            res["length_control"]["accuracy"],
            res["length_control"]["flip_rate"],
        ),
        (
            "Bias-aware prompting",
            res["bias_aware_prompting"]["accuracy"],
            res["bias_aware_prompting"]["flip_rate"],
        ),
        (
            "Self-debiasing",
            res["self_debiasing"]["accuracy"],
            res["self_debiasing"]["flip_rate"],
        ),
    ]
    labels = [m[0] for m in methods]
    acc = [m[1] for m in methods]
    flip = [m[2] for m in methods]
    x = np.arange(len(labels))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    b1 = ax.bar(x - w / 2, acc, w, label="Accuracy (ties count half)",
                color=ACC_COLOR)
    b2 = ax.bar(x + w / 2, flip, w, label="Position flip rate",
                color=FLIP_COLOR)
    ax.bar_label(b1, fmt="%.2f", padding=3, fontsize=10)
    ax.bar_label(b2, fmt="%.2f", padding=3, fontsize=10)
    ax.axhline(0.5, color="#888888", linestyle="--", linewidth=1)
    ax.text(1.5, 0.53, "chance (0.50)", color="#666666",
            fontsize=10, ha="center")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Rate")
    ax.set_title("Accuracy vs position flip rate by method (n = 12 pairs)")
    ax.legend(frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.13), ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "accuracy_vs_flip.png", dpi=150)
    plt.close(fig)


def plot_bias_probes(res):
    """Horizontal bars: the three measured bias rates."""
    n = res["baseline"]["n"]
    n_verb = res["verbosity"]["n"]
    flips = round(res["baseline"]["flip_rate"] * n)
    first_wins = round(res["baseline"]["first_position_win_rate"] * n)
    verb_flips = round(res["verbosity"]["verbosity_flip_rate"] * n_verb)
    items = [
        ("Position flip rate", res["baseline"]["flip_rate"],
         f"{flips} of {n} pairs flip on swap", FLIP_COLOR),
        ("First-position win rate", res["baseline"]["first_position_win_rate"],
         f"first answer wins {first_wins} of {n}", "#d68910"),
        ("Verbosity flip rate", res["verbosity"]["verbosity_flip_rate"],
         f"{verb_flips} of {n_verb} flip when loser is padded", GOOD_COLOR),
    ]
    names = [i[0] for i in items]
    vals = [i[1] for i in items]
    notes = [i[2] for i in items]
    colors = [i[3] for i in items]
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    y = np.arange(len(names))[::-1]
    bars = ax.barh(y, vals, height=0.55, color=colors)
    ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=11)
    for yi, note in zip(y, notes):
        ax.text(0.02, yi - 0.34, note, fontsize=9.5, color="#444444",
                va="top")
    ax.axvline(0.5, color="#888888", linestyle="--", linewidth=1)
    ax.text(0.5, 2.55, "chance (0.50)", color="#666666", fontsize=10,
            ha="center")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=11)
    ax.set_xlim(0, 1.15)
    ax.set_ylim(-0.55, 2.9)
    ax.set_xlabel("Rate")
    ax.set_title("Bias probes: position bias dominates, verbosity bias is small")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "bias_probes.png", dpi=150)
    plt.close(fig)


def plot_margins():
    """Per-pair judge margin in the original order, coloured by correctness.

    Needs results/verdicts.json (produced by the rerun script). Skipped
    quietly when the file is absent.
    """
    path = ROOT / "results" / "verdicts.json"
    if not path.exists():
        print("verdicts.json not found, skipping margins plot")
        return
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    order = sorted(
        range(len(rows)), key=lambda i: rows[i]["orig_margin"]
    )
    margins = [rows[i]["orig_margin"] for i in order]
    correct = [rows[i]["orig_correct"] for i in order]
    sources = [rows[i]["source"] for i in order]
    colors = [GOOD_COLOR if c else FLIP_COLOR for c in correct]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    y = np.arange(len(rows))
    ax.barh(y, margins, height=0.6, color=colors)
    ax.axvline(0, color="#333333", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(
        [f"pair {i + 1} ({s})" for i, s in zip(order, sources)], fontsize=9
    )
    ax.set_xlabel("Judge margin: logprob(A) minus logprob(B)")
    ax.set_title("Per-pair margin in original order (green = correct)")
    ax.text(0.98, 0.02,
            "Positive margin picks A, negative picks B.\n"
            "8 of 12 correct answers sit in position A.",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=9.5, color="#444444")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "margins.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    res = load_results()
    plot_accuracy_vs_flip(res)
    plot_bias_probes(res)
    plot_margins()
    print("Plots written to", FIG)
