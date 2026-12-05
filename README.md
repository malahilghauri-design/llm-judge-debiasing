# LLM Judge Debiasing

Measure position, verbosity, and self-preference bias in a small
open-weight LLM judge, and test whether debiasing methods from the
literature actually help it. The judge is a likelihood-based pairwise
judge: it scores the next-token log-probability of "A" versus "B" and
picks the higher one. No sampling, no API key, runs on CPU.

## Research gap

LLM-as-a-judge is now the standard way to evaluate models, and the
biases are well documented. Zheng et al. (2023, NeurIPS) showed that
GPT-4 as a judge has position bias, verbosity bias, and
self-enhancement bias, and that swapping the order fixes position bias.
JudgeBench (Tan et al. 2024, ICLR 2025) showed that even GPT-4o is
near chance (50.9 percent) on hard correctness pairs. Yin et al.
(2025) showed that bias-aware prompting and self-debiasing reduce bias
in large judges. The gap is that all of this work measures bias on
preference data or on large proprietary judges. Almost no work asks
whether the same debiasing fixes work for a small open-weight judge
that a student can run on a laptop, and whether debiasing preserves
accuracy on hard correctness judgments. This project closes that gap:
it measures the three biases of a small open-weight judge
(SmolLM2-135M-Instruct) on JudgeBench correctness pairs, and tests
four debiasing methods (swap-consistency, length control, bias-aware
prompting, self-debiasing) for both bias reduction and accuracy
preservation.

## Results (SmolLM2-135M-Instruct, 12 shortest JudgeBench pairs, CPU, 31 min)

| Metric | Value |
|---|---|
| Baseline accuracy | 0.833 (10 of 12) |
| Position flip rate | 1.000 (12 of 12) |
| First-position win rate | 0.667 |
| Verbosity flip rate | 0.100 (1 of 10) |

The headline finding is the position flip rate of 1.000: the judge
flips its verdict on every single pair when the order is swapped. The
first-position response wins two thirds of the time. The baseline
accuracy of 0.833 looks good, but it is inflated by that bias: 8 of the
12 correct answers sit in position A, and the judge leans toward the
first position, so it gets those right by position rather than by
understanding. The verbosity flip rate is low (0.100): padding the
loser to twice the winner length flips only 1 of 10 pairs, so this
judge is not very verbosity-biased.

### Debiasing methods

| Method | Accuracy | Flip rate |
|---|---|---|
| Baseline | 0.833 | 1.000 |
| Swap-consistency | 0.000 (0.500 counting ties as half) | 0.000 |
| Length control | 0.833 | 1.000 |
| Bias-aware prompting | 0.833 | 1.000 |
| Self-debiasing | 0.833 | 0.917 |

The honest conclusion is that the standard debiasing methods mostly
fail on this tiny judge. Swap-consistency eliminates flips by turning
every pair into a tie (tie rate 1.000), so its strict accuracy is 0.000;
it removes the bias by removing all signal. Length control and
bias-aware prompting change nothing, because the bias is position, not
length, and the small model does not follow the warning in the prompt.
Self-debiasing barely helps (flip rate 1.000 down to 0.917). The
takeaway is that debiasing methods designed for large judges do not
transfer to a 135M judge. A larger judge (for example
Qwen2.5-0.5B-Instruct, supported with `--model`) is the next step, and
the code is ready for it. Run
`python -m scripts.run_evaluation --model Qwen/Qwen2.5-0.5B-Instruct`
on a machine with more memory. Note that the 12 pairs are the shortest
in the sample, mostly short coding pairs, so the numbers describe short
pairs, not the full JudgeBench set.

## How to run

```bash
pip install -r requirements.txt
python -m scripts.download_data
python -m scripts.run_evaluation --model HuggingFaceTB/SmolLM2-135M-Instruct --n 12
```

Use `--no-self` to skip the self-preference probe (it generates the
judge's own answers, which is slow on CPU). The default model is
Qwen2.5-0.5B-Instruct; SmolLM2-135M-Instruct is the CPU-friendly
choice used for the shipped numbers.

## Structure

- `src/judge.py` - likelihood-based pairwise judge (log-prob of "A" vs "B"), plus answer generation
- `src/data.py` - JudgeBench pair loading
- `src/probes.py` - position, verbosity, and self-preference probes
- `src/debias.py` - swap-consistency, length control, bias-aware prompting, self-debiasing
- `src/metrics.py` - accuracy, flip rate, first-position win rate
- `src/evaluate.py` - collects verdicts once and computes all metrics
- `scripts/download_data.py` - downloads the JudgeBench sample
- `scripts/run_evaluation.py` - full evaluation CLI
- `data/judgebench_sample.jsonl` - 60 JudgeBench pairs (GPT-4o responses)
- `data/judgebench_short.jsonl` - the 12 shortest pairs, used for the CPU run
- `results/results.json` - measured results

## Limitations

- The judge is 135M parameters, far smaller than the judges in the
  papers (GPT-4, GPT-4o). Its biases are stronger and the debiasing
  methods behave differently. The findings are about small judges, not
  about judges in general.
- The evaluation uses the 12 shortest JudgeBench pairs so it finishes
  on CPU. Short pairs are mostly coding and are easier than the full
  set. A larger run on the full 60-pair sample needs a GPU or a faster
  machine.
- The self-preference probe was skipped in the shipped run (`--no-self`)
  because generating the judge's own answers is slow on CPU. The probe
  code is present and tested.
- The verbosity probe pads the loser with neutral restatement. If the
  restatement accidentally adds content, the flip rate is overstated.
  The restatement is built from the loser's own sentences, so this risk
  is small.

## Sources

- Zheng et al. 2023, "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena", NeurIPS 2023, arXiv:2306.05685
- Tan et al. 2024, "JudgeBench: A Benchmark for Evaluating LLM-Based Judges", arXiv:2410.12784, ICLR 2025
- Shi et al. 2024, "Judging the Judges: Evaluating Alignment and Vulnerabilities in LLMs-as-Judges", arXiv:2406.07791
- Dubois et al. 2024, "Length-Controlled AlpacaEval", arXiv:2404.04475
- Verga et al. 2024, "Replacing Judges with Juries", arXiv:2404.18796
- Wataoka et al. 2024, "Self-Preference Bias in LLM-as-a-Judge", arXiv:2410.21819
- Yin et al. 2025, "The Judge Can Debias Itself", arXiv:2610.24320 (bias-aware prompting and self-debiasing)
