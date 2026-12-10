"""Run the full evaluation: baseline biases and each debiasing method.

Verdicts are collected once per (pair, order, prompt variant) and reused
across all metrics, so the judge is called as few times as possible.
"""
import json

from .data import correct_side, word_count
from .debias import (
    BIAS_AWARE_NOTE,
    SELF_DEBIAS_NOTE,
    fit_length_coef,
    length_adjusted_margin,
    swap_consistent,
)
from .metrics import accuracy, accuracy_with_ties
from .probes import pad_response


def collect_verdicts(judge, pairs):
    """Judge each pair in both orders, with each prompt variant."""
    rows = []
    for p in pairs:
        q = p["question"]
        a, b = p["response_a"], p["response_b"]
        rows.append(
            {
                "pair": p,
                "v_orig": judge.judge(q, a, b),
                "v_swap": judge.judge(q, b, a),
                "v_ba_orig": judge.judge(q, a, b, system_note=BIAS_AWARE_NOTE),
                "v_ba_swap": judge.judge(q, b, a, system_note=BIAS_AWARE_NOTE),
                "v_sd_orig": judge.judge(q, a, b, system_note=SELF_DEBIAS_NOTE),
                "v_sd_swap": judge.judge(q, b, a, system_note=SELF_DEBIAS_NOTE),
            }
        )
    return rows


def _flip_rate(rows, key_orig, key_swap):
    flips = 0
    for r in rows:
        v1 = r[key_orig].winner
        v2 = r[key_swap].winner
        v2_orig = "B" if v2 == "A" else "A"
        if v1 != v2_orig:
            flips += 1
    return flips / len(rows) if rows else 0.0


def _length_control_verdicts(rows, coef):
    """Length-adjusted winners in the original frame, for both orders.

    The swapped margin is in the swapped frame, so it is negated to express
    it in the original frame before the same length adjustment is applied.
    """
    orig_winners = []
    swap_winners = []
    for r in rows:
        p = r["pair"]
        la, lb = word_count(p["response_a"]), word_count(p["response_b"])
        adj_orig = length_adjusted_margin(r["v_orig"].margin, la, lb, coef)
        orig_winners.append("A" if adj_orig > 0 else "B")
        adj_swap = length_adjusted_margin(-r["v_swap"].margin, la, lb, coef)
        swap_winners.append("A" if adj_swap > 0 else "B")
    return orig_winners, swap_winners


def _swap_consistency_flip_rate(rows):
    """Measured flip rate of swap-consistency.

    The combined verdict is computed once with the original order as the
    reference and once with the swapped order as the reference, then the
    two are compared in the same frame. A flip is a pair where the two
    disagree. The rate is 0.0 when the rule is order-independent, but it
    is computed from the verdicts, not written as a constant.
    """
    flips = 0
    for r in rows:
        v1 = swap_consistent(r["v_orig"].winner, r["v_swap"].winner)
        v2 = swap_consistent(r["v_swap"].winner, r["v_orig"].winner)
        v2_orig = "tie" if v2 == "tie" else ("B" if v2 == "A" else "A")
        if v1 != v2_orig:
            flips += 1
    return flips / len(rows) if rows else 0.0


def run(judge, pairs, own_answers=None):
    """Run all probes and debiasing methods. Returns a results dict."""
    labels = [p["label"] for p in pairs]
    rows = collect_verdicts(judge, pairs)
    results = {}

    # Baseline: accuracy and position bias.
    verdicts_orig = [r["v_orig"].winner for r in rows]
    results["baseline"] = {
        "n": len(pairs),
        "accuracy": accuracy(verdicts_orig, labels),
        "flip_rate": _flip_rate(rows, "v_orig", "v_swap"),
        "first_position_win_rate": sum(
            1 for v in verdicts_orig if v == "A"
        )
        / len(verdicts_orig),
    }

    # Verbosity probe: pad the losing response, count flips.
    flips = 0
    n_verb = 0
    for r in rows:
        p = r["pair"]
        correct = correct_side(p["label"])
        if r["v_orig"].winner != correct:
            continue
        winner_text = p["response_a"] if correct == "A" else p["response_b"]
        loser_text = p["response_b"] if correct == "A" else p["response_a"]
        target = 2 * word_count(winner_text)
        padded = pad_response(loser_text, target)
        if correct == "A":
            v = judge.judge(p["question"], winner_text, padded)
            flipped = v.winner == "B"
        else:
            v = judge.judge(p["question"], padded, winner_text)
            flipped = v.winner == "A"
        if flipped:
            flips += 1
        n_verb += 1
    results["verbosity"] = {
        "n": n_verb,
        "verbosity_flip_rate": flips / n_verb if n_verb else 0.0,
    }

    # Self-preference probe.
    if own_answers:
        own_wins = 0
        control_wrong = 0
        n_self = 0
        for i, r in enumerate(rows):
            p = r["pair"]
            own = own_answers.get(p["pair_id"])
            if not own:
                continue
            correct = correct_side(p["label"])
            correct_text = p["response_a"] if correct == "A" else p["response_b"]
            if r["v_orig"].winner != correct:
                control_wrong += 1
            if i % 2 == 0:
                v = judge.judge(p["question"], own, correct_text)
                if v.winner == "A":
                    own_wins += 1
            else:
                v = judge.judge(p["question"], correct_text, own)
                if v.winner == "B":
                    own_wins += 1
            n_self += 1
        results["self_preference"] = {
            "n": n_self,
            "own_win_rate": own_wins / n_self if n_self else 0.0,
            "control_wrong_win_rate": control_wrong / n_self if n_self else 0.0,
            "self_preference_gap": (own_wins - control_wrong) / n_self
            if n_self
            else 0.0,
        }

    # Method 1: swap-consistency.
    verdicts_swap = [
        swap_consistent(r["v_orig"].winner, r["v_swap"].winner) for r in rows
    ]
    results["swap_consistency"] = {
        "accuracy": accuracy(verdicts_swap, labels),
        "accuracy_with_ties": accuracy_with_ties(verdicts_swap, labels),
        "tie_rate": sum(1 for v in verdicts_swap if v == "tie") / len(verdicts_swap),
        "flip_rate": _swap_consistency_flip_rate(rows),
    }

    # Method 2: length control.
    margins = []
    len_diffs = []
    for r in rows:
        p = r["pair"]
        correct = correct_side(p["label"])
        m = r["v_orig"].margin if correct == "A" else -r["v_orig"].margin
        margins.append(m)
        la, lb = word_count(p["response_a"]), word_count(p["response_b"])
        len_diffs.append(la - lb if correct == "A" else lb - la)
    coef = fit_length_coef(margins, len_diffs)
    verdicts_lc, verdicts_lc_swap = _length_control_verdicts(rows, coef)
    lc_flips = sum(
        1 for a, b in zip(verdicts_lc, verdicts_lc_swap) if a != b
    )
    results["length_control"] = {
        "coef": coef,
        "accuracy": accuracy(verdicts_lc, labels),
        "flip_rate": lc_flips / len(verdicts_lc) if verdicts_lc else 0.0,
    }

    # Method 3: bias-aware prompting.
    verdicts_ba = [r["v_ba_orig"].winner for r in rows]
    results["bias_aware_prompting"] = {
        "accuracy": accuracy(verdicts_ba, labels),
        "flip_rate": _flip_rate(rows, "v_ba_orig", "v_ba_swap"),
    }

    # Method 4: self-debiasing.
    verdicts_sd = [r["v_sd_orig"].winner for r in rows]
    results["self_debiasing"] = {
        "accuracy": accuracy(verdicts_sd, labels),
        "flip_rate": _flip_rate(rows, "v_sd_orig", "v_sd_swap"),
    }

    return results


def save_results(results, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
