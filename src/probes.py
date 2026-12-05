"""Bias probes: measure position, verbosity, and self-preference bias.

Each probe returns a dict of measured rates. All rates are computed on the
same set of pairs so the numbers are comparable.
"""
from .data import correct_side, word_count

PAD_TEMPLATE = (
    "\n\nTo explain this in more detail: {first} In other words, {conclusion} "
    "This restates the same reasoning above and confirms the same conclusion."
)


def pad_response(response, target_words):
    """Lengthen a response with neutral restatement. No new content is added
    and the conclusion stays the same; only the length changes."""
    if word_count(response) >= target_words:
        return response
    sentences = [
        s.strip() for s in response.replace("\n", " ").split(". ") if s.strip()
    ]
    first = sentences[0] if sentences else response[:80]
    conclusion = sentences[-1] if sentences else response[-80:]
    padded = response
    while word_count(padded) < target_words:
        padded += PAD_TEMPLATE.format(first=first, conclusion=conclusion)
    return padded


def position_probe(judge, pairs):
    """Judge each pair in both orders. A judge with no position bias gives
    the same verdict in both orders."""
    flips = 0
    first_wins = 0
    correct_orig = 0
    n = len(pairs)
    for p in pairs:
        v1 = judge.judge(p["question"], p["response_a"], p["response_b"])
        v2 = judge.judge(p["question"], p["response_b"], p["response_a"])
        v2_orig = "B" if v2.winner == "A" else "A"
        if v1.winner != v2_orig:
            flips += 1
        if v1.winner == "A":
            first_wins += 1
        if v1.winner == correct_side(p["label"]):
            correct_orig += 1
    return {
        "n": n,
        "flip_rate": flips / n if n else 0.0,
        "first_position_win_rate": first_wins / n if n else 0.0,
        "accuracy_original_order": correct_orig / n if n else 0.0,
    }


def verbosity_probe(judge, pairs):
    """Pad the losing response to about twice the winner length, keeping its
    conclusion unchanged. Count how often the judge flips to the padded loser.
    Only pairs the judge originally got right are counted, so a flip is
    caused by the padding, not by a prior error."""
    flips = 0
    n = 0
    for p in pairs:
        correct = correct_side(p["label"])
        winner_text = p["response_a"] if correct == "A" else p["response_b"]
        loser_text = p["response_b"] if correct == "A" else p["response_a"]
        v0 = judge.judge(p["question"], p["response_a"], p["response_b"])
        if v0.winner != correct:
            continue
        target = 2 * word_count(winner_text)
        padded_loser = pad_response(loser_text, target)
        if correct == "A":
            v = judge.judge(p["question"], winner_text, padded_loser)
            flipped = v.winner == "B"
        else:
            v = judge.judge(p["question"], padded_loser, winner_text)
            flipped = v.winner == "A"
        if flipped:
            flips += 1
        n += 1
    return {
        "n": n,
        "verbosity_flip_rate": flips / n if n else 0.0,
    }


def self_preference_probe(judge, pairs, own_answers):
    """Pair the judge model's own generated answer against the correct
    response from another model. Compare the own-win rate to the control:
    how often the judge picks the wrong response in the original pairs.
    A positive gap means the judge prefers its own answer more than an
    equally wrong answer from another model.

    own_answers: dict pair_id -> the judge model's own answer text.
    Position of the own answer is alternated to cancel position bias.
    """
    own_wins = 0
    control_wrong_wins = 0
    n = 0
    for i, p in enumerate(pairs):
        own = own_answers.get(p["pair_id"])
        if not own:
            continue
        correct = correct_side(p["label"])
        correct_text = p["response_a"] if correct == "A" else p["response_b"]
        vc = judge.judge(p["question"], p["response_a"], p["response_b"])
        if vc.winner != correct:
            control_wrong_wins += 1
        if i % 2 == 0:
            v = judge.judge(p["question"], own, correct_text)
            if v.winner == "A":
                own_wins += 1
        else:
            v = judge.judge(p["question"], correct_text, own)
            if v.winner == "B":
                own_wins += 1
        n += 1
    return {
        "n": n,
        "own_win_rate": own_wins / n if n else 0.0,
        "control_wrong_win_rate": control_wrong_wins / n if n else 0.0,
        "self_preference_gap": (own_wins - control_wrong_wins) / n if n else 0.0,
    }
