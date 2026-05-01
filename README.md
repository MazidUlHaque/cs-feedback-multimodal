# CS Student Feedback — Multimodal ML Framework
### Reproducibility Package

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/)

This repository contains the complete code, data, and documentation for the paper:

> **A Multimodal Machine Learning and NLP Framework for Intelligent Analysis of Student Feedback in Computer Science Education**  
> Author One, Author Two — University Name, 2025

---

## Overview

The framework predicts instructor quality from CS student feedback surveys using a **leakage-free** target design. Key contributions:

- Leakage-free prediction target derived from three withheld Likert items
- Independent holdout (N=118) frozen before any augmentation
- Augmentation ablation: real-only → Likert-jitter → full synthesis
- Classical NLP (TF-IDF + LDA) vs modern baselines (Sentence-BERT, DistilBERT, BERTopic)
- 12 model configurations with full ablation study

**Best result:** RF Hybrid, F1 = 0.858, AUC = 0.870 on real unseen holdout.

---

## Repository Structure

```
Reproducibility_Package/
├── data/
│   ├── raw/                       # Place original survey CSV here
│   ├── processed/
│   │   ├── train_real_N470.csv    # Real training pool (pre-augmentation)
│   │   ├── train_augmented_N1450.csv  # Full augmented training set
│   │   └── holdout_real_N118.csv  # Frozen evaluation set (never seen during training)
│   ├── train_real_N470.csv
│   ├── train_augmented_N1450.csv
│   └── holdout_real_N118.csv
├── notebooks/
│   ├── EDA.ipynb                  # Exploratory data analysis
│   ├── feature_engineering.ipynb  # Feature construction walkthrough
│   └── modelling.ipynb            # Full modelling pipeline
├── src/
│   ├── preprocessing.py           # Data loading, target, partitioning
│   ├── augmentation.py            # Likert-jitter + text synthesis + KS validation
│   ├── sentiment.py               # 88-word domain-adapted lexicon
│   ├── topic_model.py             # LDA topic modelling (UMass coherence)
│   ├── embeddings.py              # Sentence-BERT, DistilBERT, BERTopic baselines
│   ├── models.py                  # All 12 model configurations
│   ├── evaluation.py              # Metrics, McNemar test, ablation utilities
│   └── figures.py                 # Publication-quality figure generation
├── outputs/
│   ├── tables/                    # CSV result tables
│   ├── figures/                   # Generated figures (PNG/PDF)
│   └── logs/                      # Training logs
├── requirements.txt
├── environment.yml
├── LICENSE
├── CITATION.cff
└── README.md                      # This file
```

---

## Setup

### Option A: Conda (Recommended)

```bash
conda env create -f environment.yml
conda activate cs-feedback-ml
```

### Option B: pip

```bash
python -m venv venv
source venv/bin/activate    # Linux/macOS
# venv\Scripts\activate     # Windows
pip install -r requirements.txt
```

### Verify Installation

```bash
python -c "import sklearn, sentence_transformers, bertopic; print('OK')"
```

---

## Dataset Description

| File | N | Description |
|------|---|-------------|
| `train_real_N470.csv` | 470 | Real student surveys — training pool |
| `train_augmented_N1450.csv` | 1,450 | Augmented training set (470 real + 980 synthetic) |
| `holdout_real_N118.csv` | 118 | Frozen holdout — evaluation only, never used in training |

**Variables (17 total):**
- 10 Likert-scale items (1–5): 7 INPUT features + 3 TARGET items
- 3 open-ended text fields
- 3 categorical fields (year, experience, CS interest)
- 1 timestamp (excluded from modelling)

**Target:** `instructor_quality_label` (binary) derived from `clarity`, `responsive`, `feedback_quality` — three items **not** available as input features.

---

## Run Order

Execute in this exact order to reproduce all results:

### Step 1: Exploratory Data Analysis
```bash
jupyter notebook notebooks/EDA.ipynb
```

### Step 2: Feature Engineering
```bash
jupyter notebook notebooks/feature_engineering.ipynb
```

### Step 3: Full Modelling Pipeline
```bash
jupyter notebook notebooks/modelling.ipynb
```
This notebook runs all 12 model configurations, the augmentation ablation, and the modern NLP baseline comparisons, and saves all result tables to `outputs/tables/`.

### Step 4: Generate Figures (Optional)
```bash
python src/figures.py
```
Saves publication-quality PNG figures to `outputs/figures/`.

---

## Reproducibility Notes

- **Random seed:** All stochastic operations use `RANDOM_STATE = 42`.
- **No data leakage:** The `holdout_real_N118.csv` file is loaded only for final evaluation. It must never be used for training, feature selection, or hyperparameter tuning.
- **Augmentation isolation:** Synthesis is applied exclusively to the training pool. Run `src/augmentation.py` only with training data as input.
- **Transformer baselines:** Sentence-BERT and DistilBERT are used without fine-tuning. Internet access required on first run to download pre-trained weights from HuggingFace Hub.
- **Expected runtime:** Classical pipeline ~5 min (CPU). Transformer baselines ~20–30 min (CPU) or ~5 min (GPU).

---

## Expected Outputs

After running all notebooks, `outputs/tables/` should contain:

| File | Description |
|------|-------------|
| `model_results.csv` | Full 12-model performance table |
| `ablation_study.csv` | NLP contribution (structured vs hybrid) |
| `augmentation_ablation.csv` | Real-only vs jitter vs full synthesis |
| `modern_baselines.csv` | Sentence-BERT, DistilBERT, BERTopic vs classical |
| `mcnemar_matrix.csv` | Pairwise significance testing |
| `hyperparameters.csv` | Best configurations per model |

---

## Citation

If you use this code or data, please cite:

```bibtex
@inproceedings{authorone2025multimodal,
  author    = {Author One and Author Two},
  title     = {A Multimodal Machine Learning and {NLP} Framework
               for Intelligent Analysis of Student Feedback
               in Computer Science Education},
  booktitle = {Proceedings of the IEEE Conference on ...},
  year      = {2025}
}
```

Or use the `CITATION.cff` file for automated citation tools.

---

## Contact

Corresponding author: [corresponding-author]@university.edu  
Issues: Please open a GitHub issue in this repository.
