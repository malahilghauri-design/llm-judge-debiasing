"""Metrics for judge evaluation."""
from .data import correct_side


def accuracy(verdicts, labels):
    """Fraction of verdicts matching the correct side. Ties count as wrong."""
    if not verdicts:
        return 0.0
    ok = sum(
        1 for v, lab in zip(verdicts, labels) if v == correct_side(lab)
    )
    return ok / len(verdicts)


def accuracy_with_ties(verdicts, labels):
    """Accuracy where a tie counts as half correct (standard for
    swap-consistency evaluation)."""
    if not verdicts:
        return 0.0
    score = 0.0
    for v, lab in zip(verdicts, labels):
        if v == "tie":
            score += 0.5
        elif v == correct_side(lab):
            score += 1.0
    return score / len(verdicts)
