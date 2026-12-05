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
from src.judge import Verdict
from src.metrics import accuracy, accuracy_with_ties
from src.probes import pad_response, position_probe, verbosity_probe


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
