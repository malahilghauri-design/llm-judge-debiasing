# Data

- `judgebench_sample.jsonl`: a deterministic sample of 60 pairs from
  JudgeBench (Tan et al. 2024, ICLR 2025), response model GPT-4o.
  Source: https://github.com/ScalerLab/JudgeBench (MIT licence).
  Downloaded with `python -m scripts.download_data`.
- `judgebench_short.jsonl`: the 12 shortest pairs from that sample
  (243 to 455 words each), used for the CPU evaluation so the run
  finishes in reasonable time. Labels are balanced (8 A>B, 4 B>A).

Each pair has a question, two responses, and a label (`A>B` or `B>A`)
naming the objectively correct response. The full JudgeBench set has
350 pairs; this project uses a sample to keep CPU runtimes manageable.
