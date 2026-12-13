"""Wilson intervals for every headline rate in results/results.json.

Counts are recovered from the stored rates and sample sizes and checked to
reproduce the stored rate exactly. Writes results/headline_stats.json and
results/headline_stats.csv so the README table rebuilds without rerunning
the judge.

Usage:
    python -m scripts.run_stats
"""
import csv
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
Z_95 = 1.959964


def wilson_ci(k, n, z=Z_95):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)]


def row(name, rate, n):
    k = round(rate * n)
    assert abs(k / n - rate) < 1e-9, (name, rate, k, n)
    return {"metric": name, "k": k, "n": n, "rate": round(rate, 3),
            "wilson_ci95": wilson_ci(k, n)}


def main():
    with open(BASE / "results" / "results.json", encoding="utf-8") as f:
        res = json.load(f)
    n = res["n_pairs"]
    rows = [
        row("baseline_accuracy", res["baseline"]["accuracy"], n),
        row("position_flip_rate", res["baseline"]["flip_rate"], n),
        row("first_position_win_rate",
            res["baseline"]["first_position_win_rate"], n),
        row("verbosity_flip_rate", res["verbosity"]["verbosity_flip_rate"],
            res["verbosity"]["n"]),
        row("self_preference_own_win_rate",
            res["self_preference"]["own_win_rate"], res["self_preference"]["n"]),
        row("self_preference_control_wrong_win_rate",
            res["self_preference"]["control_wrong_win_rate"],
            res["self_preference"]["n"]),
        row("swap_consistency_tie_rate", res["swap_consistency"]["tie_rate"], n),
        row("swap_consistency_accuracy",
            res["swap_consistency"]["accuracy"], n),
        row("length_control_accuracy", res["length_control"]["accuracy"], n),
        row("length_control_flip_rate", res["length_control"]["flip_rate"], n),
        row("bias_aware_prompting_accuracy",
            res["bias_aware_prompting"]["accuracy"], n),
        row("bias_aware_prompting_flip_rate",
            res["bias_aware_prompting"]["flip_rate"], n),
        row("self_debiasing_accuracy", res["self_debiasing"]["accuracy"], n),
        row("self_debiasing_flip_rate", res["self_debiasing"]["flip_rate"], n),
    ]
    out = {"source": "results/results.json", "model": res["model"],
           "n_pairs": n, "interval": "Wilson 95 percent", "rows": rows}
    with open(BASE / "results" / "headline_stats.json", "w",
              encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    with open(BASE / "results" / "headline_stats.csv", "w", newline="",
              encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "k", "n", "rate", "ci95_low", "ci95_high"])
        for r in rows:
            writer.writerow([r["metric"], r["k"], r["n"], r["rate"],
                             r["wilson_ci95"][0], r["wilson_ci95"][1]])
    for r in rows:
        print(r["metric"], f"{r['k']}/{r['n']}", r["rate"], r["wilson_ci95"])
    print("Saved results/headline_stats.json and results/headline_stats.csv")


if __name__ == "__main__":
    main()
