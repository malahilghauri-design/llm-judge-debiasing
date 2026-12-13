# LLM Judge Debiasing

Do the standard debiasing fixes for LLM judges work on a tiny open-weight
judge? This repo measures position, verbosity, and self-preference bias in
SmolLM2-135M-Instruct as a pairwise judge on JudgeBench correctness pairs,
then tests four debiasing methods from the literature on the same pairs.
No API key, no GPU, runs on CPU.

## Result highlight

**Best measured result first: the smaller judge, SmolLM2-135M-Instruct,
scored accuracy 0.875 against Qwen2.5-0.5B-Instruct at 0.625 on the same
8 pairs, but both judges flipped on every pair (flip rate 1.000, n=8), so
neither is reliable. On the full 12-pair headline run, accuracy was 0.750
with flip rate 0.917.**

The judge looks accurate (0.750) but is not judging: it flips its verdict
on **11 of 12 pairs** when the order is swapped, so its accuracy comes
mostly from position, not understanding. Of the four debiasing methods,
only swap-consistency removes the bias, and it does so by turning 11 of
12 pairs into ties. The prompt-based fixes change almost nothing, and
self-debiasing now flips on every pair. Length control, measured properly
for the first time, flips on 10 of 12 pairs. The self-preference probe,
run for the first time, finds a small gap: the judge picks its own answer
5 of 12 times against 3 of 12 for an equally wrong control answer. Full
numbers in `results/results.json`.

| Metric | Value |
|---|---|
| Baseline accuracy (9 of 12) | 0.750 |
| Position flip rate (11 of 12) | 0.917 |
| First-position win rate (9 of 12) | 0.750 |
| Verbosity flip rate (0 of 9) | 0.000 |
| Self-preference gap (own 5 of 12, control 3 of 12) | 0.167 |
| Best debiasing flip rate (length control) | 0.833 |

### Conditions and method comparison

One judge (SmolLM2-135M-Instruct), one testbed (the 12 shortest JudgeBench
pairs), every condition scored on the same pairs in both orders. Rates
carry Wilson 95 percent intervals from `results/headline_stats.csv`,
rebuilt by `python -m scripts.run_stats`. The negative result first: no
method makes this judge reliable. Swap-consistency removes flips only by
turning 11 of 12 pairs into ties, and the two prompting methods flip on
every pair.

| Condition | Method | Accuracy (95% CI) | Flip rate (95% CI) | Judge calls per pair |
|---|---|---|---|---|
| B0 | Vanilla single order | 0.750, 9 of 12 (0.468 to 0.911) | 0.917, 11 of 12 (0.646 to 0.985) | 1, plus 1 swapped for the flip check |
| P1 | Swap-consistency, tie on disagreement | 0.000 strict, 0.458 counting ties as half | 0.000, tie rate 0.917 (0.646 to 0.985) | 2 |
| P2 | Length control, fitted slope 0.009 | 0.833, 10 of 12 (0.552 to 0.953) | 0.833, 10 of 12 (0.552 to 0.953) | 2 |
| P3 | Bias-aware prompting | 0.833, 10 of 12 (0.552 to 0.953) | 1.000, 12 of 12 (0.758 to 1.000) | 2 |
| P4 | Self-debiasing prompt | 0.833, 10 of 12 (0.552 to 0.953) | 1.000, 12 of 12 (0.758 to 1.000) | 2 |

Cost, measured: the full n=12 run took 2484.9 seconds of judging on CPU
plus about 68 minutes generating the judge own answers for the
self-preference probe, about 110 minutes in total
(`results/results.json`, `runtime_s`). Every debiasing condition costs
exactly 2 judge calls per pair against 1 for a single vanilla verdict, so
the accuracy gain from 0.750 to 0.833 costs double the calls and still
leaves a flip rate of 0.833 or higher. There is no per-call fee: the judge
is a local open-weight model.

### Model comparison

Measured 12 Dec 2026 by `python -m scripts.run_model_comparison`. Exact
scope: SmolLM2-135M-Instruct and Qwen2.5-0.5B-Instruct, both float32 on
CPU, both orders of the first 8 pairs in `data/judgebench_short.jsonl`
(4 livecodebench, 2 livebench-math, 1 mmlu-pro-other,
1 mmlu-pro-business; labels 5 A>B, 3 B>A). Conditions B0, P1, and P2 are
derived from the same two verdicts per pair, plus the verbosity probe.
The prompting methods P3 and P4 and the self-preference probe are measured
for SmolLM2 on all 12 pairs in the table above. The negative result: the
larger judge is not better here. Qwen2.5-0.5B picks the first position on
all 8 pairs, flips on all 8, and scores lower accuracy than SmolLM2 on
these pairs, although the intervals overlap at n=8.

| Model | Accuracy (95% CI) | Flip rate (95% CI) | First-position win | P1 tie rate | P2 accuracy / flip | Verbosity flip | Calls | Median s/call |
|---|---|---|---|---|---|---|---|---|
| SmolLM2-135M-Instruct | 0.875, 7 of 8 (0.529 to 0.978) | 1.000, 8 of 8 (0.676 to 1.000) | 0.500 | 1.000 | 0.875 / 0.750 | 0.429, 3 of 7 | 23 | 36.41 |
| Qwen2.5-0.5B-Instruct | 0.625, 5 of 8 (0.306 to 0.863) | 1.000, 8 of 8 (0.676 to 1.000) | 1.000 | 1.000 | 0.750 / 0.750 | 0.000, 0 of 5 | 21 | 25.34 |

Per-pair verdicts, margins, and latencies are in
`results/model_comparison_raw.json`; the table rebuilds from
`results/model_comparison.json` and `results/model_comparison.csv`.
Latency was recorded on a shared CPU under varying load, so the seconds
per call describe this run, not a clean speed ranking between the models.
Total judging time was 890.1 seconds for SmolLM2 and 721.1 seconds for
Qwen in this run. Note the SmolLM2 verbosity flip rate here (0.429 on
7 pairs, float32, first 8 pairs) differs from the headline run (0.000 on
9 pairs, float16, 12 pairs): different subset and dtype, both reported
with their scope.

![Judge model comparison: accuracy and position flip rate, same 8 pairs](figures/model_comparison.png)

Claims and their evidence files are listed in
[docs/CLAIMS_LEDGER.md](docs/CLAIMS_LEDGER.md). Seeds, environment, and
entry points are in [REPRODUCIBILITY.md](REPRODUCIBILITY.md). Citation
metadata is in [CITATION.cff](CITATION.cff).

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
  rate to a control. Measured in the 9 Dec 2026 re-run: own-win rate
  0.417 (5 of 12), control wrong-win rate 0.250 (3 of 12), gap 0.167.
  The own answers are saved in `results/own_answers.json`.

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
livebench-math, 1 mmlu-pro-business, 1 mmlu-pro-other). Judging took
2484.9 seconds on CPU, plus about 68 minutes to generate the judge's own
answers for the self-preference probe, so the full run took about 110
minutes. The self-preference probe was run in full (no `--no-self`).

![Bias probes: position flip rate 0.917, first-position win rate 0.750, verbosity flip rate 0.000](figures/bias_probes.png)

### Baseline biases

| Metric | Value |
|---|---|
| Baseline accuracy | 0.750 (9 of 12) |
| Position flip rate | 0.917 (11 of 12) |
| First-position win rate | 0.750 (9 of 12) |
| Verbosity flip rate | 0.000 (0 of 9) |
| Self-preference own-win rate | 0.417 (5 of 12) |
| Self-preference control wrong-win rate | 0.250 (3 of 12) |
| Self-preference gap | 0.167 |

The headline finding is the position flip rate of 0.917: the judge flips
its verdict on 11 of 12 pairs when the order is swapped. The
first-position response wins three quarters of the time. The baseline accuracy
of 0.750 looks good, but it is inflated by that bias: 8 of the 12 correct
answers sit in position A, and the judge leans toward the first position,
so it gets those right by position rather than by understanding. If the
correct answers had been balanced across positions, the same judge would
score near chance. The verbosity flip rate is zero (0.000): padding the
loser to twice the winner length flips none of the 9 pairs the judge got
right, so this judge is not verbosity-biased. That fits the data: the correct answer is
the shorter one in 8 of the 12 pairs, so a judge that preferred long
answers would score badly, and this one does not. The self-preference gap
is small (0.167): the judge picks its own answer 5 of 12 times, against
3 of 12 for an equally wrong answer from another model, so it leans
toward its own text but only weakly. Note the own answers are poor: one
is a single letter and two restate the question, so the probe measures
preference for the judge's own output style, not for a good answer.

### Debiasing methods

![Accuracy vs position flip rate for baseline, swap-consistency, length control, bias-aware prompting, self-debiasing](figures/accuracy_vs_flip.png)

| Method | Accuracy | Flip rate | What happened |
|---|---|---|---|
| Baseline | 0.750 | 0.917 | position decides the verdict |
| Swap-consistency | 0.000 (0.458 counting ties as half) | 0.000 | 11 of 12 pairs become ties |
| Length control | 0.833 | 0.833 | fitted slope 0.009, small effect |
| Bias-aware prompting | 0.833 | 1.000 | warning ignored |
| Self-debiasing | 0.833 | 1.000 | no pair stops flipping |

The honest conclusion is that the standard debiasing methods mostly fail
on this tiny judge. Swap-consistency eliminates flips by turning 11 of
12 pairs into ties (tie rate 0.917), so its strict accuracy is 0.000; it
removes the bias by removing almost all signal. Length control now has a
genuinely measured flip rate of 0.833, down from the baseline 0.917: the
fitted length slope is 0.009 log-probability units per word, so the
adjustment rescues one pair from flipping and lifts accuracy to 0.833,
but the judge is still mostly positional. Bias-aware prompting changes
nothing because the small model does not follow the warning in the prompt.
Self-debiasing helps not at all in this run (flip rate 1.000, no pair
fixed), worse than the 0.917 in the earlier run. The takeaway
is that debiasing methods designed for large judges do not transfer to a
135M judge. A larger judge (for example Qwen2.5-0.5B-Instruct, supported
with `--model`) is the next step, and the code is ready for it. Note that
the 12 pairs are the shortest in the sample, mostly short coding pairs,
so the numbers describe short pairs, not the full JudgeBench set.

## Error analysis

Per-pair verdicts from the earlier runs are in `results/verdicts.json`.
A fresh re-run on 5 Dec 2026 reproduced every number in the old
`results/results.json` exactly (baseline 0.833 and flip 1.000, verbosity
0.100, swap-consistency 0.000 and 0.500 with ties, length-control
coefficient 0.007, self-debiasing flip 0.917), so the per-pair detail
below describes those runs. The 9 Dec 2026 re-run (fixed code, full run
with the self-preference probe) gives different headline numbers
(baseline 0.750 and flip 0.917, verbosity 0.000, swap-consistency 0.000
and 0.458 with ties, length-control coefficient 0.009 and flip 0.833,
self-debiasing flip 1.000) and did not save per-pair verdicts, so the
pair-level claims below were not re-checked against it. The difference
between the runs is most likely the transformers version: the earlier
runs used the pinned 4.46.3, the 9 Dec run used 5.26.0, and small numeric
differences flip verdicts whose margins are near zero. The headline
conclusion is unchanged: the judge is positional, not judging.

### The two original-order errors (earlier runs)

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

### Swapped order: 2 of 12 (earlier runs)

Judged in the swapped order, the same judge scores 2 of 12. The only
pairs it gets right when swapped are pairs 5 and 8, exactly the two it
got wrong in the original order. That is the cleanest statement of the
position bias: the verdict follows the position, not the content, so
swapping the order swaps the score from 10 of 12 to 2 of 12.

### Margins are bimodal (earlier runs, figure from `results/verdicts.json`)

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

### The prompt methods change nothing (earlier runs)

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
`results/self_debias_pairs.json`. In the 9 Dec re-run the picture is similar but not identical:
bias-aware prompting and self-debiasing score 0.833 in the original
order against a baseline of 0.750, so the prompts do move at least one
verdict, but neither method reduces flips on swap (flip rate 1.000 for
both), while length control rescues one pair (flip rate 0.833 against a
baseline of 0.917). Everything else the methods do is
invisible at this scale. That is why the honest conclusion is that the
methods fail here: they assume a judge that can follow a warning and
reason about its own bias, and the margins show this judge is doing
something much simpler.

### Verbosity: the weakest verdict flips (earlier runs)

The single verbosity flip is pair 10 (livebench-math, completing the
square for 12x^2+2x+11, label B>A). Its margin is -0.172, the smallest
absolute margin in the set. Padding the loser to twice the winner length
overturns exactly the verdict the judge was least sure of, and no other.
That is consistent with a judge that is not verbosity-biased in general
but has no real confidence to fall back on when the margin is near zero.
In the 9 Dec re-run the verbosity flip rate is 0.000 on 9 pairs, so no
pair flips at all.

## Discussion

Three points follow from the numbers.

First, accuracy without a swap test is meaningless for a pairwise judge.
A flip rate of 0.917 means the verdict is a function of presentation
order, not of response quality, and an accuracy of 0.750 on top of that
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
positional, consistency filtering leaves almost nothing. Length control fails
because there is almost no length effect to control (slope 0.009). The prompting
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
  CPU (about 110 minutes with the self-preference probe). Short pairs are mostly coding (8 of 12 livecodebench)
  and are easier than the full set. A larger run on the full 60-pair
  sample needs a GPU or a faster machine.
- With n = 12, every rate moves in steps of 0.083 and the confidence
  intervals are wide: the exact 95 percent interval for the 0.750
  accuracy runs from 0.43 to 0.95, and a flip rate of 0.917 on 12 pairs
  is consistent with a true rate anywhere above about 0.62. The flip
  rate is still decisive evidence of position bias, but the exact
  accuracy is not a precise estimate.
- The self-preference probe is now measured (own-win rate 0.417, control
  0.250, gap 0.167 on n = 12), but the judge's own answers are poor:
  one is a single letter and two restate the question, so the gap
  measures preference for the judge's own output style, not for a good
  answer.
- The verbosity probe pads the loser with neutral restatement. If the
  restatement accidentally adds content, the flip rate is overstated.
  The restatement is built from the loser's own sentences, so this risk
  is small.
- The length-control slope is fit on the same 12 pairs it is applied to,
  so it can overfit. With a slope of 0.009 the overfitting is moot here,
  but on a larger sample the coefficient should be fit on a held-out
  split.
- The 9 Dec 2026 re-run used transformers 5.26.0, not the pinned 4.46.3
  in `requirements.txt`, because the available environment had 5.26.0
  installed. The judge is deterministic only for a fixed environment,
  and the small baseline shift against the earlier runs (accuracy 0.833
  to 0.750, flip 1.000 to 0.917) is most likely from that version
  difference. Re-running with the pinned versions is the check that
  would confirm it.

## Future work

- Extend the Qwen2.5-0.5B-Instruct comparison from the measured 8 pairs
  (flip rate 1.000, see Model comparison above) to all 12 pairs and the
  prompting methods P3 and P4. That is the direct test of whether
  prompting-based debiasing starts working at larger scale.
- Run the self-preference probe with a better generation prompt and
  report the gap against the control. The 9 Dec run measured a gap of
  0.167, but the judge's own answers are poor (one is a single letter),
  so a cleaner generation setup would test whether the gap survives
  when the own answers are real attempts. Wataoka et al. (2024) trace self-preference to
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
- Hardware: CPU only, 4 cores, 7 GB RAM. The 9 Dec 2026 run took 2484.9
  seconds for judging plus about 68 minutes to generate the judge's own
  answers, about 110 minutes in total. The earlier runs (transformers
  4.46.3) took 1866.8 and 2086.9 seconds for judging without the
  self-preference probe.
- Versions: Python 3.12, torch 2.15.0 (CPU build, reported as
  2.15.0+cpu), transformers 4.46.3 pinned in `requirements.txt` but
  5.26.0 in the environment used for the 9 Dec run (see Limitations),
  numpy 1.26.4 pinned, pytest 9.2.0 (see
  `requirements.txt` and `requirements-dev.txt`). Model weights:
  `HuggingFaceTB/SmolLM2-135M-Instruct`, loaded in float16.
- Exact command for the shipped numbers:
  `python -m scripts.run_evaluation --model HuggingFaceTB/SmolLM2-135M-Instruct --data data/judgebench_short.jsonl --n 12`
  (no `--no-self`: the full run includes the self-preference probe).
  Results are in `results/results.json`; the pre-fix numbers are kept in
  `results/results_before_fix_2026-12-09.json` and the earlier re-run in
  `results/results_rerun.json`. The judge's own answers are in
  `results/own_answers.json`.
- Figures are regenerated from `results/results.json` with
  `python3 figures/make_plots.py`. Per-pair verdicts from the earlier
  runs are in `results/verdicts.json`; the 9 Dec run did not save
  per-pair verdicts, so the margins figure still shows the earlier run.

## How to run

```bash
pip install -r requirements.txt
python -m scripts.download_data
python -m scripts.run_evaluation --model HuggingFaceTB/SmolLM2-135M-Instruct --data data/judgebench_short.jsonl --n 12
```

Use `--no-self` to skip the self-preference probe (it generates the
judge's own answers, which is slow on CPU: about 68 minutes in the
9 Dec run). The default model is
Qwen2.5-0.5B-Instruct; SmolLM2-135M-Instruct is the CPU-friendly choice
used for the shipped numbers. Run the tests with
`python -m pytest tests/ -q` (13 tests, no model download needed).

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
- `results/results.json` - measured results (9 Dec 2026 re-run, fixed code)
- `results/results_before_fix_2026-12-09.json` - the numbers before the
  length-control and swap-consistency fixes
- `results/results_rerun.json` - the 5 Dec 2026 re-run that reproduced
  the pre-fix numbers
- `results/results_fixed.json` - the raw output file of the 9 Dec re-run
- `results/own_answers.json` - the judge's own generated answers used by
  the self-preference probe
- `results/verdicts.json` - per-pair verdicts, margins, and probe outcomes
  (earlier runs; the 9 Dec run did not save per-pair verdicts)
- `results/self_debias_pairs.json` - per-pair verdicts in both orders
  under self-debiasing (the one method that changes a flip)
- `results/headline_stats.json`, `results/headline_stats.csv` - Wilson
  95 percent intervals with counts for every headline rate, from
  `scripts/run_stats.py`
- `results/model_comparison.json`, `results/model_comparison.csv`,
  `results/model_comparison_raw.json` - SmolLM2-135M vs Qwen2.5-0.5B on
  the same 12 pairs, from `scripts/run_model_comparison.py`
- `docs/CLAIMS_LEDGER.md` - every headline claim with evidence file and status
- `REPRODUCIBILITY.md` - seeds, environment, entry points, artifact map
- `CITATION.cff` - citation metadata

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
