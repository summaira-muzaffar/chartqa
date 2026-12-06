# ChartQA

A controlled chart question answering package by Summaira Muzaffar, built for one purpose: measuring whether skills learned on synthetic charts transfer to real ones, and locating exactly where they break.

## What is inside

| Part | Charts | Questions | Notes |
|---|---|---|---|
| synthetic_v1 | 2,000 | 8,000 | Clean single-style generator output |
| synthetic_v2 | 2,000 | 8,000 | Style-diversified generator output |
| diagnostic_v1 | 1,220 | 2,880 | Difficulty sweeps, counterfactual twins, unanswerable split |
| real_test | 150 | 449 | Openly licensed real charts, all answers human-verified |

Question types: lookup, max, min, comparison, arithmetic, trend.
Chart types: bar, line, pie, scatter, grouped bar.

## Results (full test sets, exact-match scoring)

| Model | Synthetic test v1 (800) | Synthetic test v2 (800) | Real test (449) |
|---|---|---|---|
| Qwen2.5-VL-3B (untrained) | 53.9% | 53.6% | 52.6% |
| + LoRA v1 (final) | 71.9% | n/a | 51.7% |
| + LoRA v2 (final) | 70.5% | 66.1% | 49.2% |

Read the table honestly: fine-tuning is a strong in-domain chart model and does not improve real-chart accuracy. Style diversity alone does not fix transfer. That gap is the finding of the accompanying paper, not a defect we hide.

## Dataset

The full dataset is on Hugging Face: https://huggingface.co/datasets/summaira-muzaffar/chartqa-benchmark

## This repo (code only)

- `scripts/` — the chart generators, diagnostic generator, and dataset verification scripts.
- `notebooks/` — the v2 LoRA training notebook and the v2 full evaluation notebook (Google Colab, T4 GPU).

The paper is not in this repo. GitHub holds project code only, never paper files.

## Licenses

- Synthetic charts and questions (v1, v2, diagnostic): CC0-1.0.
- Real charts: they belong to their sources and are redistributed under their original licenses (Our World in Data CC BY, Wikimedia Commons CC BY / CC BY-SA, PubMed Central per-article licenses, World Bank CC BY). Per-chart provenance and license are recorded in the dataset metadata. If you reuse the real split, keep the attributions and, for CC BY-SA material, share derivatives alike.
