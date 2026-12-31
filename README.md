# Sovizel

An open-source, voice-biomarker risk screener for type 2 diabetes.

Sovizel estimates diabetes screening risk from a short voice sample and basic demographics (age, gender, BMI). Rather than transcribing spoken words, it analyzes language-independent acoustic features—such as MFCCs, jitter, shimmer, and spectral measures—so the approach can generalize across languages and accents without speech-to-text.

> **Disclaimer:** Sovizel is an experimental screening demo, not a medical device or clinical diagnosis.

---

## Why Sovizel

Type 2 diabetes often goes undiagnosed for years in communities with limited access to clinics or routine lab testing. Sovizel explores a low-cost, non-invasive pre-screening signal that can run on everyday devices and surface an understandable risk band alongside a recommended next step (such as seeking a clinical blood test).

This repository is the active machine learning foundation for our **Microsoft Imagine Cup 2027** project and our open research benchmark on the incremental screening value of phone-extractable acoustic features.

## Current Status (MVP Baseline)

The `modeling/` pipeline provides a reproducible, CPU-only classical ML baseline trained on public multimodal voice + demographic features (515 clips across 103 patients):

- **Patient-grouped validation:** Uses 5-fold `StratifiedGroupKFold` grouped by `Patient_ID` so clips from the same person never appear in both train and test splits.
- **No lab leakage:** Blood sugar level (`BSL`) is excluded from model inputs to keep the task a fair pre-screen.
- **Screening-focused selection:** Models are selected by **balanced accuracy** rather than raw accuracy or AUC alone.
- **Baseline performance (Logistic Regression, voice + demographics):** `0.755 ± 0.058` balanced accuracy, `0.660 ± 0.107` sensitivity, `0.849 ± 0.040` specificity, and `0.768 ± 0.122` AUC.

See [`modeling/reports/mvp_baseline_metrics.md`](modeling/reports/mvp_baseline_metrics.md) for the full comparison.

## Repository Structure

```text
sovizel/
├── .gitignore
├── README.md
└── modeling/
    ├── data/
    │   ├── raw/          # Multimodal voice + demographic CSV datasets
    │   └── processed/    # Optional processed outputs (gitignored)
    ├── models/           # Trained model artifacts (gitignored)
    ├── reports/          # Evaluation reports
    ├── load_dataset.py   # Dataset loading and feature/group splitting
    ├── train_mvp.py      # Patient-grouped CV training and evaluation
    ├── requirements.txt  # Python dependencies
    └── README.md         # Modeling setup and training guide
```

## Quickstart

See [`modeling/README.md`](modeling/README.md) for environment setup, dataset details, and training commands (`train_mvp.py` and `--voice-only` ablation).

## Roadmap

- Live microphone recording and reproducible `librosa` / `parselmouth` feature extraction
- Serving API and user-facing risk report UI
- Microsoft Azure AI integration for explanation and guidance
- Demographics-only vs. voice-only vs. combined ablation studies on locally collected audio
