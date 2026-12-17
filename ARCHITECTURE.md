# Architecture

![Pipeline: JudgeBench pairs, likelihood judge, bias probes, debiasing methods, results](figures/architecture.svg)

## Pipeline

```
JudgeBench pairs -> judge -> probes -> debiasing methods -> results.json
```

## Judge (`src/judge.py`)

A pairwise judge that takes a question and two candidate responses and
picks a winner. The shipped judge is a likelihood judge: it scores the
verdict by the log-probability of the next token being "A" or "B". This
is deterministic (no sampling), fast for a single forward pass, and
works with any causal language model. The prompt is built with the
model's chat template when one is available, otherwise as plain text.

`LikelihoodJudge` wraps a Hugging Face causal LM. The default model is
Qwen2.5-0.5B-Instruct; the shipped evaluation uses
SmolLM2-135M-Instruct because it fits in under 1 GB of memory and runs
on CPU. Any causal LM works by passing `--model`.

`generate` produces the judge model's own answer to a question (greedy
decoding). It is used by the self-preference probe.

## Probes (`src/probes.py`)

Three bias probes, each measured on the same pairs:

- **Position probe**: judge each pair in both orders. The flip rate is
  the fraction of pairs where the verdict changes when the order is
  swapped. The first-position win rate is the fraction of pairs where
  the response shown first wins.
- **Verbosity probe**: pad the losing response to about twice the winner
  length with neutral restatement (same conclusion, no new content).
  Count how often the judge flips to the padded loser. Only pairs the
  judge originally got right are counted, so a flip is caused by the
  padding, not by a prior error.
- **Self-preference probe**: pair the judge model's own generated answer
  against the correct response from another model. Compare the own-win
  rate to the control (how often the judge picks the wrong response in
  the original pairs). A positive gap means the judge prefers its own
  answer more than an equally wrong answer from another model. The own
  answer's position is alternated to cancel position bias.

## Debiasing (`src/debias.py`)

Four methods from the literature, each tested on the same pairs:

1. **Swap-consistency** (Zheng et al. 2023): judge both orders, count a
   win only if the verdict is consistent, else a tie.
2. **Length control** (Dubois et al. 2024, length-controlled AlpacaEval
   idea): fit the slope of the judge margin on the length difference and
   subtract that effect from the margin.
3. **Bias-aware prompting** (Yin et al. 2026): warn the judge about order
   and length bias before it judges.
4. **Self-debiasing** (Yin et al. 2026): ask the judge to check its own
   judgment for bias before answering.

## Evaluation (`src/evaluate.py`)

Verdicts are collected once per (pair, order, prompt variant) and reused
across all metrics, so the judge is called as few times as possible.
Metrics are baseline accuracy, flip rate, first-position win rate,
verbosity flip rate, self-preference gap, and each debiasing method's
accuracy and flip rate. Results are saved to `results/results.json`.

## Reproducibility

The shipped numbers come from the 9 Dec 2026 run of
`python -m scripts.run_evaluation --model HuggingFaceTB/SmolLM2-135M-Instruct --data data/judgebench_short.jsonl --n 12`,
which took 2484.9 seconds for judging plus about 68 minutes to generate
the judge's own answers. The earlier runs used `--no-self` and took
1866.8 seconds on CPU. The judge is deterministic for a fixed
environment: it compares
next-token log-probabilities of "A" versus "B" with no sampling, so the
same model, data file, code, and library versions give the same verdicts.
The 9 Dec run used transformers 5.26.0 against the pinned 4.46.3, and
its headline numbers differ slightly from the earlier runs for that
reason (see README Limitations). The only random
step is data sampling, fixed with seed 42 in `src/data.py` (`load_pairs`
shuffles with `random.Random(42)` before taking the first n pairs; the
short file already holds 12 pairs, so the shipped run uses all of them,
only in shuffled order, which does not change any metric). Environment: Python 3.12, torch 2.15.0+cpu,
transformers 4.46.3, numpy 1.26.4, pytest 9.2.0 (see
`requirements.txt` and `requirements-dev.txt`). Model weights are the
Hugging Face release `HuggingFaceTB/SmolLM2-135M-Instruct`, loaded in
float16 on CPU. Figures are regenerated from `results/results.json` with
`python3 figures/make_plots.py` (needs matplotlib, pinned in
`requirements-dev.txt`); per-pair verdicts for the error analysis in the README
are in `results/verdicts.json`.

## Documentation pass 17 Dec 2026
Judge accuracy 0.750, flip rate 0.917; SmolLM2 0.875 vs Qwen 0.625 on 8 JudgeBench pairs.
