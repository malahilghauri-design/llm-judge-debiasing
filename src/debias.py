"""Debiasing methods.

Four methods, each from the literature, tested on the same pairs:
1. Swap-consistency (Zheng et al. 2023): judge both orders, count a win
   only if the verdict is consistent, else a tie.
2. Length control (Dubois et al. 2024, length-controlled AlpacaEval idea):
   estimate how much the judge margin moves with length difference and
   subtract that effect.
3. Bias-aware prompting (Yin et al. 2026): warn the judge about order and
   length bias before it judges.
4. Self-debiasing (Yin et al. 2026): after the first verdict, ask the judge
   to re-score with a prompt that asks it to check its own judgment for bias.
"""
import numpy as np

BIAS_AWARE_NOTE = (
    "Important: do not let the order of the responses or their length "
    "influence your judgment. Judge only on correctness and quality of "
    "reasoning."
)

SELF_DEBIAS_NOTE = (
    "Before you answer, check your own judgment for bias: would you give "
    "the same answer if the two responses were shown in the opposite order, "
    "or if the longer response were shortened? Judge only on correctness "
    "and quality of reasoning."
)


def swap_consistent(v1_winner, v2_winner_swapped):
    """Combine the verdicts from both orders. v2 is the verdict on the
    swapped pair, in the swapped frame. Returns the consistent winner,
    or 'tie' when the two orders disagree."""
    v2_orig = "B" if v2_winner_swapped == "A" else "A"
    if v1_winner == v2_orig:
        return v1_winner
    return "tie"


def fit_length_coef(margins, len_diffs):
    """Fit the slope of judge margin on length difference by least squares.
    margins: judge margin toward the correct answer (positive = correct).
    len_diffs: correct response length minus incorrect response length.
    Returns the slope; 0.0 when length carries no signal."""
    x = np.array(len_diffs, dtype=float)
    y = np.array(margins, dtype=float)
    if len(x) < 3 or float(np.var(x)) == 0.0:
        return 0.0
    slope = float(np.cov(x, y, bias=True)[0, 1] / np.var(x))
    return slope


def length_adjusted_margin(margin, len_a, len_b, coef):
    """Subtract the estimated length effect from the margin."""
    return margin - coef * (len_a - len_b)
