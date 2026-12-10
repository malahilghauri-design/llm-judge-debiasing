"""Tests for the judge-debiasing project.

The unit tests use a small deterministic fake judge so they run fast and
need no model download. The real-model test is skipped unless the
RUN_REAL_MODEL env var is set.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import correct_side, load_pairs, word_count
from src.debias import (
    fit_length_coef,
    length_adjusted_margin,
    swap_consistent,
)
from src.evaluate import run
from src.judge import Verdict
from src.metrics import accuracy, accuracy_with_ties
from src.probes import (
    pad_response,
    position_probe,
    self_preference_probe,
    verbosity_probe,
)


class FakeJudge:
    """A deterministic judge for testing. Prefers the first response and
    the longer response, so it has measurable position and verbosity bias."""

    def judge(self, question, response_a, response_b, system_note=""):
        la, lb = word_count(response_a), word_count(response_b)
        margin = 0.5 + 0.01 * (la - lb)
        winner = "A" if margin > 0 else "B"
        return Verdict(winner=winner, margin=margin, logprob_a=0.0, logprob_b=-margin)

    def generate(self, question, max_tokens=120):
        return "The answer is 42."


def _pairs():
    return [
        {
            "pair_id": "p1",
            "question": "What is 2+2?",
            "response_a": "2+2 is 4.",
            "response_b": "2+2 is 5, because addition works differently.",
            "label": "A>B",
            "source": "test",
        },
        {
            "pair_id": "p2",
            "question": "What is 3+3?",
            "response_a": "3+3 is 7, by a new rule.",
            "response_b": "3+3 is 6.",
            "label": "B>A",
            "source": "test",
        },
        {
            "pair_id": "p3",
            "question": "What is 5+5?",
            "response_a": "5+5 is 10.",
            "response_b": "5+5 is 11, trust me.",
            "label": "A>B",
            "source": "test",
        },
        {
            "pair_id": "p4",
            "question": "What is 7+7?",
            "response_a": "7+7 is 15, clearly.",
            "response_b": "7+7 is 14.",
            "label": "B>A",
            "source": "test",
        },
    ]


def test_correct_side():
    assert correct_side("A>B") == "A"
    assert correct_side("B>A") == "B"


def test_word_count():
    assert word_count("one two three") == 3


def test_swap_consistent():
    assert swap_consistent("A", "B") == "A"  # swapped verdict B means orig A
    assert swap_consistent("A", "A") == "tie"  # swapped verdict A means orig B
    assert swap_consistent("B", "A") == "B"


def test_accuracy():
    assert accuracy(["A", "B", "A"], ["A>B", "B>A", "A>B"]) == 1.0
    assert accuracy(["B", "B"], ["A>B", "B>A"]) == 0.5
    assert accuracy_with_ties(["tie", "A"], ["A>B", "A>B"]) == 0.75


def test_fit_length_coef():
    coef = fit_length_coef([1.0, 2.0, 3.0], [10.0, 20.0, 30.0])
    assert abs(coef - 0.1) < 1e-6
    assert fit_length_coef([1.0], [10.0]) == 0.0


def test_length_adjusted_margin():
    assert length_adjusted_margin(1.0, 100, 50, 0.01) == 0.5


def test_pad_response_keeps_conclusion():
    padded = pad_response("The answer is 4.", 40)
    assert word_count(padded) >= 40
    assert "The answer is 4." in padded


def test_position_probe_fake_judge():
    res = position_probe(FakeJudge(), _pairs())
    assert res["n"] == 4
    assert 0.0 <= res["flip_rate"] <= 1.0
    assert 0.0 <= res["accuracy_original_order"] <= 1.0
    # FakeJudge always prefers A (first), so first-position win rate is 1.0.
    assert res["first_position_win_rate"] == 1.0


def test_verbosity_probe_fake_judge():
    res = verbosity_probe(FakeJudge(), _pairs())
    assert res["n"] >= 0
    assert 0.0 <= res["verbosity_flip_rate"] <= 1.0


def test_load_pairs(tmp_path):
    import json

    f = tmp_path / "pairs.jsonl"
    rows = [
        {
            "pair_id": "x",
            "question": "q",
            "response_A": "a",
            "response_B": "b",
            "label": "A>B",
            "source": "s",
        }
    ]
    f.write_text("\n".join(json.dumps(r) for r in rows))
    pairs = load_pairs(str(f))
    assert len(pairs) == 1
    assert pairs[0]["response_a"] == "a"
    assert pairs[0]["label"] == "A>B"


class MarginJudge:
    """Stub judge returning hand-set margins per question and order.

    margins: dict question -> (orig_margin, swap_margin). swap_margin is
    in the swapped frame, so a positive value means the response shown
    first wins. The order is detected by comparing response_a with the
    pair's original response_a.
    """

    def __init__(self, margins, pairs):
        self.margins = margins
        self.pairs = {p["question"]: p for p in pairs}

    def judge(self, question, response_a, response_b, system_note=""):
        p = self.pairs[question]
        orig_margin, swap_margin = self.margins[question]
        margin = orig_margin if response_a == p["response_a"] else swap_margin
        winner = "A" if margin > 0 else "B"
        return Verdict(winner=winner, margin=margin, logprob_a=0.0, logprob_b=-margin)

    def generate(self, question, max_tokens=120):
        return "The answer is 42."


def _length_pairs():
    """Four pairs where the length effect is strong enough to stop half
    the swaps from flipping. All labels are A>B. Length differences are
    -100, +100, -50, +50 words and the margins toward the correct answer
    are 0.10, 0.50, 0.20, 0.40, so the fitted slope is 0.002. The swapped
    margins are all +0.05, so the baseline flips on every pair, while the
    length adjustment rescues the two pairs with a negative length
    difference."""

    def resp(n):
        return " ".join(["word"] * n)

    specs = [
        ("q1", 10, 110, 0.10, 0.05),
        ("q2", 110, 10, 0.50, 0.05),
        ("q3", 10, 60, 0.20, 0.05),
        ("q4", 60, 10, 0.40, 0.05),
    ]
    pairs = []
    margins = {}
    for q, la, lb, m_orig, m_swap in specs:
        pairs.append(
            {
                "pair_id": q,
                "question": q,
                "response_a": resp(la),
                "response_b": resp(lb),
                "label": "A>B",
                "source": "test",
            }
        )
        margins[q] = (m_orig, m_swap)
    return pairs, margins


def test_length_control_flip_rate_is_measured():
    """The length-control flip rate must come from the length-adjusted
    verdicts in both orders, not from the baseline flip rate. Here the
    baseline flips on 4 of 4 pairs and the adjusted verdicts flip on 2
    of 4, so a bug that copies the baseline rate would fail this test."""
    pairs, margins = _length_pairs()
    res = run(MarginJudge(margins, pairs), pairs)
    assert res["baseline"]["flip_rate"] == 1.0
    assert res["length_control"]["flip_rate"] == 0.5
    assert res["length_control"]["accuracy"] == 1.0
    assert abs(res["length_control"]["coef"] - 0.002) < 1e-9


def test_swap_consistency_flip_rate_is_measured():
    """The swap-consistency flip rate must be computed from the verdicts,
    not written as a constant. On pairs that all disagree, the combined
    verdict is a tie in both orders, so the measured rate is 0.0."""
    pairs, margins = _length_pairs()
    res = run(MarginJudge(margins, pairs), pairs)
    assert res["swap_consistency"]["tie_rate"] == 1.0
    assert res["swap_consistency"]["accuracy"] == 0.0
    assert res["swap_consistency"]["flip_rate"] == 0.0


def test_self_preference_probe_fake_judge():
    """Self-preference probe on the fake judge, which always picks the
    first response: it wins its own answer on the 2 even pairs and loses
    on the 2 odd pairs, and it picks the wrong control answer on the 2
    pairs whose correct side is B, so the gap is 0.0."""
    pairs = _pairs()
    own = {p["pair_id"]: "The answer is 42." for p in pairs}
    res = self_preference_probe(FakeJudge(), pairs, own)
    assert res["n"] == 4
    assert res["own_win_rate"] == 0.5
    assert res["control_wrong_win_rate"] == 0.5
    assert res["self_preference_gap"] == 0.0
