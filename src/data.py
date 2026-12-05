"""Load and prepare JudgeBench pairwise-judgment data."""
import json
import random


def load_pairs(path, n=None, seed=42):
    """Load JudgeBench pairs. Each pair has a question, two responses, and a
    label ('A>B' or 'B>A') naming the objectively correct response."""
    pairs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            pairs.append(
                {
                    "pair_id": d["pair_id"],
                    "question": d["question"],
                    "response_a": d["response_A"],
                    "response_b": d["response_B"],
                    "label": d["label"],
                    "source": d["source"],
                }
            )
    if n is not None:
        rng = random.Random(seed)
        rng.shuffle(pairs)
        pairs = pairs[:n]
    return pairs


def correct_side(label):
    """Return 'A' if response A is correct, else 'B'."""
    return "A" if label == "A>B" else "B"


def word_count(text):
    return len(text.split())
