# Kaggle Disaster Tweets

## About

This repository classifies whether a tweet describes a real disaster. It is a rules-compliant pipeline for Kaggle's [Natural Language Processing with Disaster Tweets](https://www.kaggle.com/competitions/nlp-getting-started) competition.

The first submitted file, `best_submission.csv`, blends a BERTweet probability ensemble with a sparse TF-IDF model. That submission placed **49th** on the public leaderboard.

The pipeline was improved after that result. The later workflow is `notebooks/07_disaster_tweet_classifier.ipynb`. It still uses only the training labels. It adds a second BERTweet that also sees the keyword, DeBERTa-v3, Twitter-RoBERTa, and a high-confidence pseudo-label pass, then blends those models from out-of-fold scores. The full run takes about 8–12 hours.

## Approach

The first leaderboard run progressed through four stages:

1. **Sparse baseline** – TF-IDF features with out-of-fold threshold selection.
2. **BERTweet fine-tuning** – cross-validated transformer fine-tuning on the full training set.
3. **Multi-seed ensemble** – probability averaging across BERTweet seeds to reduce variance.
4. **Final blend** – an OOF-selected combination of the BERTweet ensemble and the sparse model, which produced the best local score.

A fifth, experimental notebook explores a row-ID-aware prior. It's kept separate from the main pipeline since it depends on how strictly you want to interpret the competition's rules on ID leakage, see [Validation Principles](#validation-principles).

`CHAMPIONSHIP_README.md` documents the earlier classical baseline (text cleaning, engineered features, stacked models) that seeded this approach before the BERTweet stages were added.

## Quick Start

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/jupyter notebook
```

Run the notebooks in order:

1. `notebooks/02_sparse_tfidf_ensemble.ipynb`
2. `notebooks/03_bertweet_finetuning.ipynb`
3. `notebooks/04_probability_ensemble.ipynb` (needs multiple BERTweet seed artifacts)
4. `notebooks/05_bertweet_sparse_blend.ipynb` for the final blend

For a single documented version of the complete workflow, use `notebooks/07_disaster_tweet_classifier.ipynb`.

Each notebook includes diagnostics: data quality, feature behavior, OOF probability separation, threshold search, model agreement, and blend selection.

## Repository Layout

```text
.
├── data/
│   ├── train.csv
│   └── test.csv
├── notebooks/
│   ├── README.md
│   ├── 07_disaster_tweet_classifier.ipynb
│   ├── 01_original_stacked_baseline.ipynb
│   ├── 02_sparse_tfidf_ensemble.ipynb
│   ├── 03_bertweet_finetuning.ipynb
│   ├── 04_probability_ensemble.ipynb
│   ├── 05_bertweet_sparse_blend.ipynb
│   └── 06_id_aware_blend_experiment.ipynb
├── README.md
└── requirements.txt
```

Generated files (`.venv/`, `.hf_cache/`, `artifacts/`, submission CSVs) are gitignored and rebuilt locally.

## Notebook Guide

| Notebook | Purpose | Main output |
| --- | --- | --- |
| `notebooks/07_disaster_tweet_classifier.ipynb` | Complete training and blending workflow with EDA and OOF diagnostic charts | Model predictions and submission files |
| `01_original_stacked_baseline.ipynb` | Classical text-cleaning, engineered-feature, and stacked-model baseline | `championship_submission.csv` |
| `02_sparse_tfidf_ensemble.ipynb` | Fast sparse TF-IDF model with OOF threshold selection | `sparse_submission.csv`, `artifacts/sparse*/predictions.npz` |
| `03_bertweet_finetuning.ipynb` | BERTweet cross-validation fine-tuning | `bertweet_submission.csv`, `artifacts/bertweet*/predictions.npz` |
| `04_probability_ensemble.ipynb` | Multi-seed probability averaging | `bertweet_two_seed_submission.csv`, `artifacts/bertweet_ensemble_predictions.npz` |
| `05_bertweet_sparse_blend.ipynb` | OOF-selected BERTweet + sparse blend | `best_submission.csv`, `artifacts/best_metadata.json` |
| `06_id_aware_blend_experiment.ipynb` | Experimental row-ID prior blend, research only | `id_aware_submission.csv`, `artifacts/id_aware_predictions.npz` |

## Full Pipeline Notebook

Open `notebooks/07_disaster_tweet_classifier.ipynb` and run the cells through the definitions. In the last cell, uncomment `run_all()` and run that cell. That is the improved pipeline. It downloads pretrained models and takes about 8–12 hours. The notebook leaves the call commented out so Run All does not start training by itself. When it finishes, the Kaggle file is `best_submission.csv`.

## Result Preview
<img width="928" height="295" alt="Screenshot 2026-08-28 at 4 06 53 PM" src="https://github.com/user-attachments/assets/8ed7365f-c0e5-4406-af2c-42c6f8010dc9" />


## Validation Principles

- Thresholds are selected from out-of-fold predictions using F1, never the leaderboard.
- Blend weights come from OOF validation, not leaderboard feedback.
- The pipelines never read, infer, or hard-code test labels.
- The ID-aware notebook (06) is kept separate as an experiment. Review the competition's rules on ID-based leakage before submitting anything derived from it.
