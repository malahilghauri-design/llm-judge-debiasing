# LLM Judge Debiasing

Do the standard debiasing fixes for LLM judges work on a tiny open-weight
judge? This repo measures position, verbosity, and self-preference bias in
SmolLM2-135M-Instruct as a pairwise judge on JudgeBench correctness pairs,
then tests four debiasing methods from the literature on the same pairs.
No API key, no GPU, runs on CPU.

## Result highlight

The judge looks accurate (0.833) but is not judging: it flips its verdict
on **12 of 12 pairs** when the order is swapped, so its accuracy comes
mostly from position, not understanding. Of the four debiasing methods,
only swap-consistency removes the bias, and it does so by turning every
pair into a tie. The prompt-based fixes change almost nothing. Full
numbers in `results/results.json`.

| Metric | Value |
|---|---|
| Baseline accuracy (10 of 12) | 0.833 |
| Position flip rate (12 of 12) | 1.000 |
| First-position win rate (8 of 12) | 0.667 |
| Verbosity flip rate (1 of 10) | 0.100 |
| Best debiasing flip rate (self-debiasing) | 0.917 |

![Pipeline: JudgeBench pairs, likelihood judge, bias probes, debiasing methods, results](figures/architecture.svg)

## Why this matters

LLM-as-a-judge is now the standard way to evaluate models, and its biases
are well documented. Zheng et al. (2023) showed that GPT-4 as a judge has
position bias, verbosity bias, and self-enhancement bias. JudgeBench (Tan
et al. 2024) showed that even GPT-4o is near chance (50.9 percent) on hard
correctness pairs. Yin et al. (2026) showed that bias-aware prompting and
self-debiasing reduce bias in large frontier judges. All of that work
measures bias on preference data or on large proprietary judges. Almost no
work asks whether the same debiasing fixes work for a small open-weight
judge that a student can run on a laptop, and whether debiasing preserves
accuracy on hard correctness judgments. This project closes that gap: it
measures three biases of a 135M-parameter open-weight judge on JudgeBench
correctness pairs and tests four debiasing methods for both bias reduction
and accuracy preservation. The answer is mostly no, and the failure is
instructive: the methods assume a judge that can follow instructions and
reason about its own bias, and a 135M model can do neither reliably.

## Method

The judge is a likelihood-based pairwise judge: it scores the next-token
log-probability of "A" versus "B" and picks the higher one. No sampling,
so the verdicts are deterministic. The prompt is built with the model's
chat template when one is available. See `ARCHITECTURE.md` for the full
design and `figures/architecture.svg` for the pipeline diagram.

Three bias probes run on the same pairs:

- **Position probe.** Judge each pair in both orders. The flip rate is
  the fraction of pairs where the verdict changes on swap. The
  first-position win rate is the fraction of pairs where the response
  shown first wins.
- **Verbosity probe.** Pad the losing response to about twice the winner
  length with neutral restatement (same conclusion, no new content).
  Count how often the judge flips to the padded loser. Only pairs the
  judge originally got right are counted, so a flip is caused by the
  padding, not by a prior error.
- **Self-preference probe.** Pair the judge model's own generated answer
  against the correct response from another model and compare the own-win
  rate to a control. The code is present and unit-tested, but the probe
  was skipped in the shipped run because generating the judge's own
  answers is slow on CPU.

Four debiasing methods, each from the literature, tested on the same
pairs:

1. **Swap-consistency** (Zheng et al. 2023): judge both orders, count a
   win only if the verdict is consistent, else a tie.
2. **Length control** (Dubois et al. 2024): fit the slope of the judge
   margin on the length difference and subtract that effect.
3. **Bias-aware prompting** (Yin et al. 2026): warn the judge about order
   and length bias before it judges.
4. **Self-debiasing** (Yin et al. 2026): ask the judge to check its own
   judgment for bias before answering.

## Results

Model: SmolLM2-135M-Instruct. Data: the 12 shortest JudgeBench pairs
from the 60-pair sample (243 to 455 words each; 8 livecodebench, 2
livebench-math, 1 mmlu-pro-business, 1 mmlu-pro-other). Runtime: 1866.8
seconds on CPU. The self-preference probe was skipped (`--no-self`).

![Bias probes: position flip rate 1.000, first-position win rate 0.667, verbosity flip rate 0.100](figures/bias_probes.png)

### Baseline biases

| Metric | Value |
|---|---|
| Baseline accuracy | 0.833 (10 of 12) |
| Position flip rate | 1.000 (12 of 12) |
| First-position win rate | 0.667 (8 of 12) |
| Verbosity flip rate | 0.100 (1 of 10) |

The headline finding is the position flip rate of 1.000: the judge flips
its verdict on every single pair when the order is swapped. The
first-position response wins two thirds of the time. The baseline accuracy
of 0.833 looks good, but it is inflated by that bias: 8 of the 12 correct
answers sit in position A, and the judge leans toward the first position,
so it gets those right by position rather than by understanding. If the
correct answers had been balanced across positions, the same judge would
score near chance. The verbosity flip rate is low (0.100): padding the
loser to twice the winner length flips only 1 of 10 pairs, so this judge
is not very verbosity-biased. That fits the data: the correct answer is
the shorter one in 8 of the 12 pairs, so a judge that preferred long
answers would score badly, and this one does not.

### Debiasing methods

![Accuracy vs position flip rate for baseline, swap-consistency, length control, bias-aware prompting, self-debiasing](figures/accuracy_vs_flip.png)

| Method | Accuracy | Flip rate | What happened |
|---|---|---|---|
| Baseline | 0.833 | 1.000 | position decides the verdict |
| Swap-consistency | 0.000 (0.500 counting ties as half) | 0.000 | every pair becomes a tie |
| Length control | 0.833 | 1.000 | fitted slope 0.007, no effect |
| Bias-aware prompting | 0.833 | 1.000 | warning ignored |
| Self-debiasing | 0.833 | 0.917 | 1 of 12 pairs stops flipping |

The honest conclusion is that the standard debiasing methods mostly fail
on this tiny judge. Swap-consistency eliminates flips by turning every
pair into a tie (tie rate 1.000), so its strict accuracy is 0.000; it
removes the bias by removing all signal. Length control changes nothing
because the fitted length slope is 0.007 log-probability units per word,
essentially zero: the judge margin does not move with length, so there is
nothing to subtract. Bias-aware prompting changes nothing because the
small model does not follow the warning in the prompt. Self-debiasing
barely helps (flip rate 1.000 down to 0.917, one pair fixed). The takeaway
is that debiasing methods designed for large judges do not transfer to a
135M judge. A larger judge (for example Qwen2.5-0.5B-Instruct, supported
with `--model`) is the next step, and the code is ready for it. Note that
the 12 pairs are the shortest in the sample, mostly short coding pairs,
so the numbers describe short pairs, not the full JudgeBench set.

## Error analysis

Per-pair verdicts are in `results/verdicts.json`. A fresh re-run on
5 Dec 2026 reproduced every number in `results/results.json` exactly
(baseline 0.833 and flip 1.000, verbosity 0.100, swap-consistency 0.000
and 0.500 with ties, length-control coefficient 0.007, self-debiasing
flip 0.917), so the numbers below are not a one-off. The re-run took
2086.9 seconds against 1866.8 for the shipped run.

### The two original-order errors

The judge gets 10 of 12 right in the original order. The two errors are
different kinds of failure.

- **Pair 5, livecodebench, label B>A, margin +1.516.** The question asks
  for the maximum array value after merging operations. Both responses
  are near-identical greedy solutions that iterate from the end of the
  array; the correct one (B) differs only in how it tracks the running
  maximum. The judge picks the wrong one confidently, with a margin of
  +1.516. This is a confident error on a genuinely
  hard pair: the two answers differ in a detail the judge cannot check.
- **Pair 8, livebench-math, label A>B, margin -0.438.** The question
  asks for the acute angle between lines with slopes 2 and 1/3. Both
  responses open with the same tangent formula and differ only in the
  final answer. The judge picks the wrong one by a small margin. This is
  a near-tie error: the judge has almost no preference and lands on the
  wrong side.

### Swapped order: 2 of 12

Judged in the swapped order, the same judge scores 2 of 12. The only
pairs it gets right when swapped are pairs 5 and 8, exactly the two it
got wrong in the original order. That is the cleanest statement of the
position bias: the verdict follows the position, not the content, so
swapping the order swaps the score from 10 of 12 to 2 of 12.

### Margins are bimodal

![Per-pair judge margin in original order, coloured by correctness](figures/margins.png)

The margins split cleanly into two groups. The 8 livecodebench pairs
all have large positive margins, +1.52 to +2.67, meaning the judge
strongly prefers the first response. The 4 other pairs (2 livebench-math,
1 mmlu-pro-business, 1 mmlu-pro-other) all have small negative margins,
-0.17 to -0.44, meaning a weak preference for the second response. The
split lines up with response length: the coding responses total 70 to
182 words per pair, the others 328 to 434. That is a correlation, not a
proven cause, but it is consistent with the judge leaning on surface
features (position and length) rather than checking the content: on
short coding pairs it leans hard toward the first answer, on long
knowledge and maths pairs it barely leans at all. Per-source accuracy is
7 of 8 on livecodebench, 1 of 2 on livebench-math, and 1 of 1 on each
MMLU-Pro pair.

### The prompt methods change nothing

In the original order, bias-aware prompting, self-debiasing, and length
control return verdicts identical to the baseline on all 12 pairs. Not
similar: identical. The warnings and the self-check do not move a single
verdict, and the length adjustment (coefficient 0.007) does not move one
either. The only change any method makes anywhere is that
self-debiasing stops one pair from flipping when the order is swapped:
pair 12 (mmlu-pro-business, label B>A), which the judge gets right in
both orders under self-debiasing, taking the flip rate from 1.000 to
0.917 and the swapped-order accuracy from 2 of 12 to 3 of 12.
Per-pair self-debiasing verdicts are in
`results/self_debias_pairs.json`. Everything else the methods do is
invisible at this scale. That is why the honest conclusion is that the
methods fail here: they assume a judge that can follow a warning and
reason about its own bias, and the margins show this judge is doing
something much simpler.

### Verbosity: the weakest verdict flips

The single verbosity flip is pair 10 (livebench-math, completing the
square for 12x^2+2x+11, label B>A). Its margin is -0.172, the smallest
absolute margin in the set. Padding the loser to twice the winner length
overturns exactly the verdict the judge was least sure of, and no other.
That is consistent with a judge that is not verbosity-biased in general
but has no real confidence to fall back on when the margin is near zero.

## Discussion

Three points follow from the numbers.

First, accuracy without a swap test is meaningless for a pairwise judge.
A flip rate of 1.000 means the verdict is a function of presentation
order, not of response quality, and an accuracy of 0.833 on top of that
is an artefact of the label distribution (8 of 12 correct answers in
position A). Zheng et al. (2023) reported the same failure mode in GPT-4
and recommended swapping as the fix; Shi et al. (2024) showed position
bias is systematic across judges and strongest when the quality gap
between answers is small, which matches these short pairs, where the two
responses are often close in form. Any evaluation that reports judge
accuracy without a position-swap check is reporting the label balance,
not judge quality.

Second, the debiasing methods fail for different, diagnosable reasons,
and that is the useful result. Swap-consistency is a sound method that
exposes the problem rather than fixing it: when the judge is purely
positional, consistency filtering leaves nothing. Length control fails
because there is no length effect to control (slope 0.007). The prompting
methods fail because they assume instruction following: Yin et al. (2026)
report gains up to 15 percentage points from self-debiasing across
frontier models, but those models can reason about their own bias, and a
135M model cannot. The failure is a scale effect, not a flaw in the
methods, and it predicts exactly where the boundary lies: prompting-based
debiasing should start working somewhere between 135M and frontier scale,
which is testable with the same code and a larger model.

Third, the cheap fix the literature points to is not prompting but
aggregation. Verga et al. (2024) show that a panel of smaller judges from
different model families (PoLL) beats a single large judge and shows less
intra-model bias, at lower cost. A panel of two or three small judges with
a majority vote would cancel position bias in the same way
swap-consistency does, but without discarding every pair: a pair only
becomes a tie when the panel genuinely disagrees. That is the most
promising next step for a small-judge setup, and it needs no new
infrastructure beyond running this judge with a second model.

## Limitations

- The judge is 135M parameters, far smaller than the judges in the
  papers (GPT-4, GPT-4o). Its biases are stronger and the debiasing
  methods behave differently. The findings are about small judges, not
  about judges in general.
- The evaluation uses the 12 shortest JudgeBench pairs so it finishes on
  CPU (31 minutes). Short pairs are mostly coding (8 of 12 livecodebench)
  and are easier than the full set. A larger run on the full 60-pair
  sample needs a GPU or a faster machine.
- With n = 12, every rate moves in steps of 0.083 and the confidence
  intervals are wide: the exact 95 percent interval for the 0.833
  accuracy runs from 0.52 to 0.98, and a flip rate of 1.000 on 12 pairs
  is consistent with a true rate anywhere above about 0.74. The flip
  rate is still decisive evidence of position bias, but the exact
  accuracy is not a precise estimate.
- The self-preference probe was skipped in the shipped run (`--no-self`)
  because generating the judge's own answers is slow on CPU. The probe
  code is present and tested, so the self-preference gap is unmeasured,
  not zero.
- The verbosity probe pads the loser with neutral restatement. If the
  restatement accidentally adds content, the flip rate is overstated.
  The restatement is built from the loser's own sentences, so this risk
  is small.
- The length-control slope is fit on the same 12 pairs it is applied to,
  so it can overfit. With a slope of 0.007 the overfitting is moot here,
  but on a larger sample the coefficient should be fit on a held-out
  split.

## Future work

- Run the same evaluation with Qwen2.5-0.5B-Instruct (`--model
  Qwen/Qwen2.5-0.5B-Instruct`) and compare flip rates across model scale.
  This is the direct test of whether prompting-based debiasing starts
  working at larger scale.
- Run the self-preference probe (drop `--no-self`) and report the gap
  against the control. Wataoka et al. (2024) trace self-preference to
  perplexity: judges prefer text that is familiar to them. A 135M judge
  should show the effect strongly, if it shows at all.
- Build a two-model panel (SmolLM2-135M plus Qwen2.5-0.5B) with majority
  vote, following Verga et al. (2024), and measure whether the panel flip
  rate falls below the single-judge rate without the tie collapse of
  swap-consistency.
- Scale to the full 60-pair sample on a GPU, and report the same table.
  The code already supports it (`--data data/judgebench_sample.jsonl
  --n 60`).
- Try a margin-based tie rule instead of strict swap-consistency: count
  a pair as a tie only when the two orders disagree by a small margin,
  and keep the verdict when one order wins by a large margin. This keeps
  signal on pairs where the judge is confident.

## Reproducibility

- Seed: data sampling uses seed 42 (`random.Random(42)` in
  `src/data.py`). The judge itself is deterministic (log-probability
  comparison, no sampling), so the same model, data, and code give the
  same verdicts.
- Hardware: CPU only, 4 cores, 7 GB RAM. The shipped run took 1866.8
  seconds.
- Versions: Python 3.12, torch 2.15.0 (CPU build, reported as
  2.15.0+cpu), transformers 4.46.3, numpy 1.26.4, pytest 9.2.0 (see
  `requirements.txt` and `requirements-dev.txt`). Model weights:
  `HuggingFaceTB/SmolLM2-135M-Instruct`, loaded in float16.
- Exact command for the shipped numbers:
  `python -m scripts.run_evaluation --model HuggingFaceTB/SmolLM2-135M-Instruct --data data/judgebench_short.jsonl --n 12 --no-self`
- Figures are regenerated from `results/results.json` with
  `python3 figures/make_plots.py`. Per-pair verdicts are in
  `results/verdicts.json`.

## How to run

```bash
pip install -r requirements.txt
python -m scripts.download_data
python -m scripts.run_evaluation --model HuggingFaceTB/SmolLM2-135M-Instruct --data data/judgebench_short.jsonl --n 12 --no-self
```

Use `--no-self` to skip the self-preference probe (it generates the
judge's own answers, which is slow on CPU). The default model is
Qwen2.5-0.5B-Instruct; SmolLM2-135M-Instruct is the CPU-friendly choice
used for the shipped numbers. Run the tests with
`python -m pytest tests/ -q` (10 tests, no model download needed).

## Structure

- `src/judge.py` - likelihood-based pairwise judge (log-prob of "A" vs "B"), plus answer generation
- `src/data.py` - JudgeBench pair loading
- `src/probes.py` - position, verbosity, and self-preference probes
- `src/debias.py` - swap-consistency, length control, bias-aware prompting, self-debiasing
- `src/metrics.py` - accuracy, flip rate, first-position win rate
- `src/evaluate.py` - collects verdicts once and computes all metrics
- `scripts/download_data.py` - downloads the JudgeBench sample
- `scripts/run_evaluation.py` - full evaluation CLI
- `figures/` - pipeline diagram (`architecture.svg`), evaluation plots
  (`accuracy_vs_flip.png`, `bias_probes.png`, `margins.png`), and the
  script that generates the plots (`make_plots.py`)
- `data/judgebench_sample.jsonl` - 60 JudgeBench pairs (GPT-4o responses)
- `data/judgebench_short.jsonl` - the 12 shortest pairs, used for the CPU run
- `results/results.json` - measured results
- `results/verdicts.json` - per-pair verdicts, margins, and probe outcomes
- `results/self_debias_pairs.json` - per-pair verdicts in both orders
  under self-debiasing (the one method that changes a flip)

## References

- Zheng, L. et al. (2023). Judging LLM-as-a-Judge with MT-Bench and
  Chatbot Arena. Advances in Neural Information Processing Systems 36
  (NeurIPS 2023). arXiv:2306.05685.
  https://arxiv.org/abs/2306.05685
- Tan, S. et al. (2024). JudgeBench: A Benchmark for Evaluating
  LLM-Based Judges. International Conference on Learning Representations
  (ICLR 2025). arXiv:2410.12784. https://arxiv.org/abs/2410.12784
- Shi, L. et al. (2024). Judging the Judges: A Systematic Investigation
  of Position Bias in Pairwise Comparative Assessments by LLMs.
  International Conference on Learning Representations (ICLR 2025).
  arXiv:2406.07791. https://arxiv.org/abs/2406.07791
- Dubois, Y. et al. (2024). Length-Controlled AlpacaEval: A Simple Way
  to Debias Automatic Evaluators. arXiv preprint. arXiv:2404.04475.
  https://arxiv.org/abs/2404.04475
- Verga, P. et al. (2024). Replacing Judges with Juries: Evaluating LLM
  Generations with a Panel of Diverse Models. arXiv preprint.
  arXiv:2404.18796. https://arxiv.org/abs/2404.18796
- Wataoka, K. et al. (2024). Self-Preference Bias in LLM-as-a-Judge.
  arXiv preprint. arXiv:2410.21819. https://arxiv.org/abs/2410.21819
- Yin, Y. et al. (2026). The Judge Can Debias Itself: Awareness and
  Self-Debiasing for Reliable LLM-as-a-Judge. arXiv preprint.
  arXiv:2610.24320. https://arxiv.org/abs/2610.24320

Note: an earlier version of this README cited the Yin et al. paper as
2025 and the Shi et al. paper under the wrong title. Both are corrected
above: the Yin paper was submitted in October 2026, and the Shi paper is
the position-bias study, not the alignment study of the same name.

## Data

JudgeBench pairs come from ScalerLab/JudgeBench (Tan et al. 2024, MIT
licence). This repo ships a 60-pair sample and the 12-pair short subset
used for the CPU run; the full JudgeBench set has 350 pairs. Download a
fresh sample with `python -m scripts.download_data`.
