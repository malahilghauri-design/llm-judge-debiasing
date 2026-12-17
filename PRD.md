# PRD: LLM Judge Debiasing

Author: Malahil Ghauri, BS Artificial Intelligence, The Islamia University of Bahawalpur.

## Problem
Do the standard debiasing fixes for LLM judges work on a tiny open-weight
judge? This repo measures position, verbosity, and self-preference bias in
SmolLM2-135M-Instruct as a pairwise judge on JudgeBench correctness pairs,
then tests four debiasing methods from the literature on the same pairs.
No API key, no GPU, runs on CPU.

## Users
Students, researchers and judges evaluating this work. Primary user is named in README.

## Scope
In scope: code, evaluation, figures, demo and documentation in this folder.
Out of scope: paid services, private data, unapproved public claims.

## Success criteria
Measured results, not claims: Judge accuracy 0.750, flip rate 0.917; SmolLM2 0.875 vs Qwen 0.625 on 8 JudgeBench pairs.

## Requirements
- Frozen evaluation protocol, baselines and oracle where possible
- Accuracy tables, graphs, cost and latency where relevant
- Claims ledger, reproducibility, citation
- Speakable brief before any interview, pitch or submission
