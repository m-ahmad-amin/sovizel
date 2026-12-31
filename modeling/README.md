# Modeling

Diabetes risk MVP on the Kaggle multimodal voice + demographics dataset.

## Layout

```
modeling/
  data/raw/          dataset CSVs
  data/processed/    cleaned outputs (optional)
  models/            trained joblib + metrics.json
  reports/           metric summaries
  load_dataset.py
  train_mvp.py
```

## Data

Source: [Multimodel Voice with Demographic Diabetes Dataset](https://www.kaggle.com/datasets/pawankumarpatidar87/multimodel-voice-with-demographic-diabetes-dataset)

| File | Use |
|------|-----|
| `data/raw/voice_diabetes_515.csv` | main training set (default) |
| `data/raw/voice_diabetes_balanced_190.csv` | smaller balanced subset |
| `data/raw/voice_diabetes_age_matched_140.csv` | age-matched pairs |

Main set: 515 rows, 103 patients (5 clips each), 304 voice features + age/gender/BMI, label 0/1.

## Setup (Git Bash)

From the repo root:

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install -U pip
python -m pip install -r modeling/requirements.txt
```

Later sessions:

```bash
source .venv/Scripts/activate
```

Check the venv is active (`(.venv)` in the prompt):

```bash
which python
```

If raw CSVs are missing:

```bash
kaggle datasets download pawankumarpatidar87/multimodel-voice-with-demographic-diabetes-dataset -p modeling/data/raw/_dl --unzip
cp modeling/data/raw/_dl/515voice_309features_age35-60_WithPatient_ID.csv modeling/data/raw/voice_diabetes_515.csv
cp modeling/data/raw/_dl/MaxflowDataset190_WithPatientID.csv modeling/data/raw/voice_diabetes_balanced_190.csv
cp modeling/data/raw/_dl/Bipartite_AgeMatched_14Pairs_140Rows.csv modeling/data/raw/voice_diabetes_age_matched_140.csv
```

## Train

Default (voice + age/gender/BMI), patient-grouped CV.
Model is chosen by **balanced accuracy** (better for imbalanced screening than AUC alone):

```bash
source .venv/Scripts/activate
cd modeling
python train_mvp.py
```

Voice features only:

```bash
python train_mvp.py --voice-only
```

Other CSV:

```bash
python train_mvp.py --csv data/raw/voice_diabetes_balanced_190.csv
```

Outputs:

- `models/mvp_*.joblib`
- `models/metrics.json`
- `reports/mvp_baseline_metrics.md`

Screening demo only. Not a medical diagnosis.
