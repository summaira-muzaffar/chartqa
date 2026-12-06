# ChartQA

By Summaira Muzaffar.

## What it does

ChartQA tests one question: do skills learned on synthetic charts transfer to real charts?

- It builds synthetic charts with a program that controls how hard each chart is.
- It fine-tunes a vision language model on those synthetic charts.
- A vision language model is a model that reads both images and text.
- It then tests the same model on real charts with human verified answers.
- The finding: the model improves a lot on synthetic charts and does not improve on real charts.

## What is inside

| Part | Charts | Questions | Notes |
|---|---|---|---|
| synthetic_v1 | 2,000 | 8,000 | Clean charts, one style |
| synthetic_v2 | 2,000 | 8,000 | Same charts, many styles |
| diagnostic_v1 | 1,220 | 2,880 | Difficulty tests, twin charts, unanswerable questions |
| real_test | 150 | 449 | Real charts, all answers checked by hand |

- Question types: lookup, max, min, comparison, arithmetic, trend.
- Chart types: bar, line, pie, scatter, grouped bar.

## Dataset

The full dataset is on Hugging Face: https://huggingface.co/datasets/summaira-muzaffar/chartqa-benchmark

## How to run it

- `scripts/` holds the chart generators, the diagnostic generator, and the dataset checks.
- `notebooks/` holds the training notebook and the full evaluation notebook.
- Run the notebooks in Google Colab on a T4 GPU.
- Training uses LoRA fine-tuning of Qwen2.5-VL-3B.
- LoRA is a method that trains a small add-on to a large model instead of retraining the whole model.

## Results

Scores are exact match on the full test sets. Exact match means the answer must match the correct answer word for word.

| Model | Synthetic test v1 (800) | Synthetic test v2 (800) | Real test (449) |
|---|---|---|---|
| Qwen2.5-VL-3B, untrained | 53.9% | 53.6% | 52.6% |
| + LoRA v1, final | 71.9% | n/a | 51.7% |
| + LoRA v2, final | 70.5% | 66.1% | 49.2% |

What the table says, in plain words:

- Fine-tuning works well on synthetic charts.
- It does not help on real charts.
- More chart styles in training did not fix that.
- The gap is the finding of the paper, not a defect we hide.

## This repo (code only)

- This repo holds code only.
- The paper is not in this repo.
- GitHub holds project code only, never paper files.

## Licenses

- Synthetic charts and questions (v1, v2, diagnostic): CC0-1.0.
- Real charts belong to their sources.
- They are shared under their original licenses: Our World in Data (CC BY), Wikimedia Commons (CC BY / CC BY-SA), PubMed Central (per article licenses), World Bank (CC BY).
- Each real chart has its source and license recorded in the dataset.
- If you reuse the real split, keep the attributions.
- For CC BY-SA material, share your work alike.
