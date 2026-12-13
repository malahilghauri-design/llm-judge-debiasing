"""Model comparison: two small open-weight judges on the same 8 pairs.

Scope, exact: SmolLM2-135M-Instruct and Qwen2.5-0.5B-Instruct, both
float32 on CPU, both orders of the first 8 pairs in data/judgebench_short.jsonl
(4 livecodebench, 2 livebench-math, 1 mmlu-pro-other, 1 mmlu-pro-business; labels 5 A>B, 3 B>A).
The full 12-pair headline run for SmolLM2 is in results/results.json; this
comparison uses 8 pairs so both models finish on CPU in one session, and
the exact scope is stated in every table that uses it.
From those two verdicts per pair this derives baseline accuracy, position
flip rate, first-position win rate, swap-consistency (P1) and length
control (P2), plus the verbosity probe (one extra call on pairs the judge
got right). The prompting methods (P3, P4) and self-preference probe are
measured for SmolLM2 in results/results.json; this comparison covers the
conditions that need no extra prompt variant, for both models, paired on
identical pairs. Per-call latency is recorded.

Verdicts checkpoint to results/model_comparison_raw.json after every pair,
so an interrupted run resumes where it stopped. Final tables:
results/model_comparison.json and results/model_comparison.csv.

Usage:
    python -m scripts.run_model_comparison
"""
import csv
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_stats import wilson_ci
from src.data import correct_side, load_pairs, word_count
from src.debias import fit_length_coef, length_adjusted_margin, swap_consistent
from src.judge import LikelihoodJudge
from src.metrics import accuracy, accuracy_with_ties
from src.probes import pad_response

BASE = Path(__file__).resolve().parent.parent
MODELS = ["HuggingFaceTB/SmolLM2-135M-Instruct",
          "Qwen/Qwen2.5-0.5B-Instruct"]
RAW = BASE / "results" / "model_comparison_raw.json"


def load_raw():
    if RAW.exists():
        with open(RAW, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_raw(raw):
    with open(RAW, "w", encoding="utf-8") as f:
        json.dump(raw, f, indent=2)


def timed_judge(judge, question, a, b):
    t0 = time.perf_counter()
    verdict = judge.judge(question, a, b)
    return verdict, round(time.perf_counter() - t0, 2)


def collect(model_name, pairs, raw):
    done = raw.setdefault(model_name, {})
    todo = [p for p in pairs if p["pair_id"] not in done]
    if not todo:
        print(model_name, "already complete", flush=True)
        return
    judge = LikelihoodJudge(model_name, dtype="float32")
    for p in todo:
        q, a, b = p["question"], p["response_a"], p["response_b"]
        v_orig, t_orig = timed_judge(judge, q, a, b)
        v_swap, t_swap = timed_judge(judge, q, b, a)
        row = {
            "source": p["source"], "label": p["label"],
            "orig_winner": v_orig.winner, "orig_margin": v_orig.margin,
            "swap_winner": v_swap.winner, "swap_margin": v_swap.margin,
            "latency_s": [t_orig, t_swap],
        }
        correct = correct_side(p["label"])
        if v_orig.winner == correct:
            winner = a if correct == "A" else b
            loser = b if correct == "A" else a
            padded = pad_response(loser, 2 * word_count(winner))
            if correct == "A":
                v_verb, t_verb = timed_judge(judge, q, winner, padded)
                row["verbosity_flipped"] = v_verb.winner == "B"
            else:
                v_verb, t_verb = timed_judge(judge, q, padded, winner)
                row["verbosity_flipped"] = v_verb.winner == "A"
            row["latency_s"].append(t_verb)
        done[p["pair_id"]] = row
        save_raw(raw)
        print(model_name, len(done), "of", len(pairs), "pairs",
              "orig", row["orig_winner"], "swap", row["swap_winner"],
              flush=True)
    del judge


def summarise(model_name, pairs, rows_by_id):
    rows = [rows_by_id[p["pair_id"]] for p in pairs]
    labels = [p["label"] for p in pairs]
    n = len(pairs)
    orig = [r["orig_winner"] for r in rows]
    flips = sum(1 for r in rows
                if r["orig_winner"] != ("B" if r["swap_winner"] == "A"
                                        else "A"))
    swap_verdicts = [swap_consistent(r["orig_winner"], r["swap_winner"])
                     for r in rows]
    margins, len_diffs = [], []
    for p, r in zip(pairs, rows):
        correct = correct_side(p["label"])
        margins.append(r["orig_margin"] if correct == "A"
                       else -r["orig_margin"])
        la, lb = word_count(p["response_a"]), word_count(p["response_b"])
        len_diffs.append(la - lb if correct == "A" else lb - la)
    coef = fit_length_coef(margins, len_diffs)
    lc_orig, lc_swap = [], []
    for p, r in zip(pairs, rows):
        la, lb = word_count(p["response_a"]), word_count(p["response_b"])
        adj = length_adjusted_margin(r["orig_margin"], la, lb, coef)
        lc_orig.append("A" if adj > 0 else "B")
        adj_swap = length_adjusted_margin(-r["swap_margin"], la, lb, coef)
        lc_swap.append("A" if adj_swap > 0 else "B")
    lc_flips = sum(1 for x, y in zip(lc_orig, lc_swap) if x != y)
    verb = [r["verbosity_flipped"] for r in rows
            if "verbosity_flipped" in r]
    latencies = [t for r in rows for t in r["latency_s"]]
    acc_k = round(accuracy(orig, labels) * n)
    lc_k = round(accuracy(lc_orig, labels) * n)
    return {
        "model": model_name, "n_pairs": n, "dtype": "float32",
        "baseline_accuracy": round(accuracy(orig, labels), 3),
        "baseline_accuracy_k": acc_k,
        "baseline_accuracy_ci95": wilson_ci(acc_k, n),
        "position_flip_rate": round(flips / n, 3), "flips": flips,
        "position_flip_ci95": wilson_ci(flips, n),
        "first_position_win_rate": round(
            sum(1 for v in orig if v == "A") / n, 3),
        "swap_consistency_accuracy": round(
            accuracy(swap_verdicts, labels), 3),
        "swap_consistency_accuracy_with_ties": round(
            accuracy_with_ties(swap_verdicts, labels), 3),
        "swap_consistency_tie_rate": round(
            sum(1 for v in swap_verdicts if v == "tie") / n, 3),
        "length_control_coef": round(coef, 4),
        "length_control_accuracy": round(accuracy(lc_orig, labels), 3),
        "length_control_accuracy_k": lc_k,
        "length_control_flip_rate": round(lc_flips / n, 3),
        "verbosity_n": len(verb),
        "verbosity_flip_rate": round(sum(verb) / len(verb), 3) if verb else None,
        "judge_calls": len(latencies),
        "median_latency_s_per_call": round(statistics.median(latencies), 2),
        "total_judging_s": round(sum(latencies), 1),
    }


def main():
    import torch

    torch.set_num_threads(2)
    pairs = load_pairs(str(BASE / "data" / "judgebench_short.jsonl"), n=8)
    raw = load_raw()
    for model_name in MODELS:
        collect(model_name, pairs, raw)
    summaries = [summarise(m, pairs, raw[m]) for m in MODELS]
    out = {
        "scope": "Both models float32 on CPU, both orders of the first 8 pairs "
                 "in data/judgebench_short.jsonl. Conditions B0, P1 and P2 "
                 "derived from the same two verdicts per pair, plus the "
                 "verbosity probe. Prompting methods P3 and P4 and the "
                 "self-preference probe are in results/results.json for "
                 "SmolLM2-135M-Instruct.",
        "run_date": "2026-12-12",
        "models": summaries,
    }
    with open(BASE / "results" / "model_comparison.json", "w",
              encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    fields = list(summaries[0].keys())
    with open(BASE / "results" / "model_comparison.csv", "w", newline="",
              encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summaries)
    for s in summaries:
        print(s, flush=True)
    print("Saved results/model_comparison.json and .csv", flush=True)


if __name__ == "__main__":
    main()
