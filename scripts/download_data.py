"""Download JudgeBench data and save a sample to data/.

Source: ScalerLab/JudgeBench (Tan et al. 2024, ICLR 2025), MIT licence.
The full file has 350 pairs; this script saves a deterministic sample.
"""
import json
import random
import sys
import urllib.request
from pathlib import Path

URL = (
    "https://raw.githubusercontent.com/ScalerLab/JudgeBench/main/"
    "data/dataset%3Djudgebench%2Cresponse_model%3Dgpt-4o-2024-05-13.jsonl"
)


def main(n=60, seed=42):
    out = Path(__file__).resolve().parent.parent / "data" / "judgebench_sample.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL, timeout=120) as r:
        lines = r.read().decode("utf-8").splitlines()
    pairs = [json.loads(x) for x in lines if x.strip()]
    rng = random.Random(seed)
    rng.shuffle(pairs)
    sample = pairs[:n]
    with open(out, "w", encoding="utf-8") as f:
        for d in sample:
            f.write(json.dumps(d) + "\n")
    print(f"Saved {len(sample)} of {len(pairs)} pairs to {out}")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    main(n=n)
