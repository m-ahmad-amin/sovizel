# Sovizel

AI-powered voice biomarker screener for type 2 diabetes risk.

Sovizel analyzes language-independent acoustic voice features (MFCCs, jitter, shimmer, spectral measures) alongside basic demographics (age, gender, BMI) to estimate diabetes risk.

> **Disclaimer:** Screening demo only. Not a medical diagnosis.

## Repository Structure

```text
sovizel/
├── .gitignore
├── README.md
└── modeling/
    ├── data/
    │   ├── raw/          # Kaggle voice + demographic CSV datasets
    │   └── processed/    # Optional processed outputs (gitignored)
    ├── models/           # Trained model artifacts (gitignored)
    ├── reports/          # Evaluation reports
    ├── load_dataset.py   # Dataset loading and feature/group splitting
    ├── train_mvp.py      # Patient-grouped CV training and evaluation
    ├── requirements.txt  # Python dependencies
    └── README.md         # Modeling setup and training guide
```

## Quickstart

See [`modeling/README.md`](modeling/README.md) for environment setup, dataset details, and training commands.
