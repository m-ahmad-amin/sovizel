# Sovizel MVP baseline

Dataset: `voice_diabetes_515.csv`
Rows: 515 | Patients: 103 | Diabetes patients: 24
Features: 307 | CV: StratifiedGroupKFold (5 folds)
Demographics in model: True
Selection metric: `balanced_accuracy` (best for imbalanced screening; not raw accuracy or AUC alone)

Screening demo only. Not a medical diagnosis.

Selected model: **logreg**

| Metric | Score |
|--------|-------|
| Balanced accuracy | 0.755 +/- 0.058 |
| Sensitivity | 0.660 +/- 0.107 |
| Specificity | 0.849 +/- 0.040 |
| AUC | 0.768 +/- 0.122 |
| Accuracy | 0.804 +/- 0.040 |
| F1 | 0.608 +/- 0.083 |

## All models

| Model | Balanced accuracy | Sensitivity | Specificity | AUC | F1 |
|-------|-------------------|-------------|-------------|-----|----|
| logreg (selected) | 0.755 +/- 0.058 | 0.660 +/- 0.107 | 0.849 +/- 0.040 | 0.768 +/- 0.122 | 0.608 +/- 0.083 |
| rf | 0.513 +/- 0.023 | 0.042 +/- 0.044 | 0.985 +/- 0.015 | 0.814 +/- 0.085 | 0.074 +/- 0.074 |
