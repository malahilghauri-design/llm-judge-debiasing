"""Run the full judge evaluation and save results to results/results.json.

Usage:
    python -m scripts.run_evaluation --model Qwen/Qwen2.5-0.5B-Instruct --n 24
    python -m scripts.run_evaluation --model HuggingFaceTB/SmolLM2-360M-Instruct --n 24 --no-self
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import load_pairs
from src.evaluate import run, save_results
from src.judge import LikelihoodJudge


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--data", default="data/judgebench_sample.jsonl")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--out", default="results/results.json")
    ap.add_argument("--no-self", action="store_true",
                    help="skip the self-preference probe (saves generation time)")
    args = ap.parse_args()

    pairs = load_pairs(args.data, n=args.n)
    print(f"Loaded {len(pairs)} pairs from {args.data}")
    judge = LikelihoodJudge(args.model, dtype=args.dtype)
    print(f"Judge loaded: {args.model}")

    own_answers = None
    if not args.no_self:
        own_answers = {}
        t0 = time.time()
        for p in pairs:
            own_answers[p["pair_id"]] = judge.generate(p["question"])
        print(f"Generated {len(own_answers)} own answers in {time.time() - t0:.1f}s")
        # Save the generated answers so the self-preference probe can be
        # checked and re-run without generating them again.
        own_path = Path(args.out).parent / "own_answers.json"
        with open(own_path, "w", encoding="utf-8") as f:
            json.dump(own_answers, f, indent=2)
        print(f"Own answers saved to {own_path}")

    t0 = time.time()
    results = run(judge, pairs, own_answers=own_answers)
    results["model"] = args.model
    results["n_pairs"] = len(pairs)
    results["runtime_s"] = round(time.time() - t0, 1)
    save_results(results, args.out)
    print(f"Done in {time.time() - t0:.1f}s. Results saved to {args.out}")
    print(f"Baseline accuracy: {results['baseline']['accuracy']:.3f}, "
          f"flip rate: {results['baseline']['flip_rate']:.3f}")
    print(f"Verbosity flip rate: {results['verbosity']['verbosity_flip_rate']:.3f}")


if __name__ == "__main__":
    main()
