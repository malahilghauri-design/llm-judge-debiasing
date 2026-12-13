# Claims Ledger

Every headline claim, the evidence file that supports it, and its status.
Status meanings: supported means measured in the cited file; earlier run
means measured in a named earlier run whose per-pair detail is saved, while
the headline run saved aggregate numbers only.

| Claim | Evidence | Status |
|---|---|---|
| Baseline accuracy 0.750, 9 of 12, Wilson 95% CI 0.468 to 0.911 | `results/results.json` (`baseline`), `results/headline_stats.csv` | Supported |
| Position flip rate 0.917, 11 of 12, Wilson 95% CI 0.646 to 0.985 | `results/results.json` (`baseline.flip_rate`), `results/headline_stats.csv` | Supported |
| First-position win rate 0.750, 9 of 12 | `results/results.json` (`baseline.first_position_win_rate`) | Supported |
| Accuracy is inflated by label balance: 8 of 12 correct answers sit in position A | `data/judgebench_short.jsonl` labels, README Discussion | Supported |
| Verbosity flip rate 0.000, 0 of 9, Wilson 95% CI 0.000 to 0.299 | `results/results.json` (`verbosity`), `results/headline_stats.csv` | Supported |
| Self-preference gap 0.167: own-win 0.417 (5 of 12) vs control 0.250 (3 of 12) | `results/results.json` (`self_preference`), `results/own_answers.json` | Supported. Own answers are poor quality, stated in README. |
| Swap-consistency flip rate 0.000 only by tie rate 0.917; strict accuracy 0.000, 0.458 counting ties as half | `results/results.json` (`swap_consistency`) | Supported, negative result stated in README headline area |
| Length control accuracy 0.833, flip rate 0.833, fitted slope 0.009 | `results/results.json` (`length_control`) | Supported. Slope fit on the same 12 pairs, stated in README Limitations. |
| Bias-aware prompting accuracy 0.833, flip rate 1.000 | `results/results.json` (`bias_aware_prompting`) | Supported, negative result stated in README headline area |
| Self-debiasing accuracy 0.833, flip rate 1.000, no pair stops flipping | `results/results.json` (`self_debiasing`) | Supported, negative result stated in README headline area |
| Full n=12 run cost 2484.9 seconds judging plus about 68 minutes own-answer generation on CPU | `results/results.json` (`runtime_s`), README Results | Supported |
| Earlier runs: baseline accuracy 0.833, flip rate 1.000, swapped-order accuracy 2 of 12, margins bimodal by source | `results/results_rerun.json`, `results/verdicts.json`, `figures/margins.png` | Earlier run (transformers 4.46.3). Per-pair claims describe those runs, labelled as such in README Error analysis. |
| Headline run used transformers 5.26.0, not the pinned 4.46.3, and small numeric differences move near-zero margins | README Limitations, `requirements.txt` | Supported as a recorded environment difference |
| Model comparison, 8 pairs, float32, 12 Dec 2026: SmolLM2 accuracy 0.875 (7 of 8), flip rate 1.000 (8 of 8), first-position win 0.500, verbosity flip 0.429 (3 of 7) | `results/model_comparison.json`, `results/model_comparison_raw.json` | Supported for the stated scope: first 8 pairs, float32 |
| Model comparison: Qwen2.5-0.5B accuracy 0.625 (5 of 8), flip rate 1.000 (8 of 8), first-position win 1.000, verbosity flip 0.000 (0 of 5) | `results/model_comparison.json`, `results/model_comparison_raw.json` | Supported for the stated scope. Larger model not better here, stated in README headline area; intervals overlap at n=8 |
| Model comparison length control: SmolLM2 accuracy 0.875 flip 0.750, Qwen accuracy 0.750 flip 0.750; swap-consistency tie rate 1.000 for both | `results/model_comparison.json` | Supported for the stated scope |
| Model comparison latency: median 36.41 s/call SmolLM2 (23 calls, 890.1 s total), 25.34 s/call Qwen (21 calls, 721.1 s total) | `results/model_comparison.json`, `results/model_comparison_raw.json` | Supported for this run on a shared CPU under varying load; not a clean speed ranking, stated in README |
| JudgeBench GPT-4o accuracy near 50.9 percent on hard pairs; Zheng et al. position, verbosity, self-enhancement bias in GPT-4 | README References | Literature values, not measured here |
