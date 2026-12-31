from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from load_dataset import DEFAULT_CSV, load_raw, split_xy

SEED = 42
ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
N_SPLITS = 5


def build_models() -> dict[str, Pipeline]:
    return {
        "logreg": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        solver="liblinear",
                        class_weight="balanced",
                        max_iter=2000,
                        random_state=SEED,
                    ),
                ),
            ]
        ),
        "rf": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        class_weight="balanced",
                        random_state=SEED,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def evaluate(model: Pipeline, x, y, groups) -> dict[str, float]:
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    metrics = {
        "accuracy": [],
        "balanced_accuracy": [],
        "f1": [],
        "auc": [],
        "sensitivity": [],
        "specificity": [],
    }

    for train_idx, test_idx in cv.split(x, y, groups):
        fold_model = clone(model)
        fold_model.fit(x[train_idx], y[train_idx])
        pred = fold_model.predict(x[test_idx])
        proba = fold_model.predict_proba(x[test_idx])[:, 1]
        yt = y[test_idx]

        tp = int(((pred == 1) & (yt == 1)).sum())
        tn = int(((pred == 0) & (yt == 0)).sum())
        fp = int(((pred == 1) & (yt == 0)).sum())
        fn = int(((pred == 0) & (yt == 1)).sum())

        metrics["accuracy"].append(accuracy_score(yt, pred))
        metrics["balanced_accuracy"].append(balanced_accuracy_score(yt, pred))
        metrics["f1"].append(f1_score(yt, pred, zero_division=0))
        metrics["auc"].append(roc_auc_score(yt, proba))
        metrics["sensitivity"].append(tp / (tp + fn) if (tp + fn) else 0.0)
        metrics["specificity"].append(tn / (tn + fp) if (tn + fp) else 0.0)

    out = {}
    for key, values in metrics.items():
        out[key] = float(np.mean(values))
        out[f"{key}_std"] = float(np.std(values))
    return out


def fmt(mean: float, std: float) -> str:
    return f"{mean:.3f} +/- {std:.3f}"


def write_report(payload: dict, path: Path) -> None:
    best = payload["best_model"]
    s = payload["models"][best]
    lines = [
        "# Sovizel MVP baseline",
        "",
        f"Dataset: `{payload['dataset']}`",
        f"Rows: {payload['n_rows']} | Patients: {payload['n_patients']} | "
        f"Diabetes patients: {payload['n_diabetes_patients']}",
        f"Features: {payload['n_features']} | CV: StratifiedGroupKFold ({N_SPLITS} folds)",
        f"Demographics in model: {payload['include_demographics']}",
        f"Selection metric: `{payload['selection_metric']}` "
        "(best for imbalanced screening; not raw accuracy or AUC alone)",
        "",
        "Screening demo only. Not a medical diagnosis.",
        "",
        f"Selected model: **{best}**",
        "",
        "| Metric | Score |",
        "|--------|-------|",
        f"| Balanced accuracy | {fmt(s['balanced_accuracy'], s['balanced_accuracy_std'])} |",
        f"| Sensitivity | {fmt(s['sensitivity'], s['sensitivity_std'])} |",
        f"| Specificity | {fmt(s['specificity'], s['specificity_std'])} |",
        f"| AUC | {fmt(s['auc'], s['auc_std'])} |",
        f"| Accuracy | {fmt(s['accuracy'], s['accuracy_std'])} |",
        f"| F1 | {fmt(s['f1'], s['f1_std'])} |",
        "",
        "## All models",
        "",
        "| Model | Balanced accuracy | Sensitivity | Specificity | AUC | F1 |",
        "|-------|-------------------|-------------|-------------|-----|----|",
    ]
    for name, m in payload["models"].items():
        mark = " (selected)" if name == best else ""
        lines.append(
            f"| {name}{mark} | {fmt(m['balanced_accuracy'], m['balanced_accuracy_std'])} | "
            f"{fmt(m['sensitivity'], m['sensitivity_std'])} | "
            f"{fmt(m['specificity'], m['specificity_std'])} | "
            f"{fmt(m['auc'], m['auc_std'])} | "
            f"{fmt(m['f1'], m['f1_std'])} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument(
        "--voice-only",
        action="store_true",
        help="Train on voice features only (exclude age, gender, BMI)",
    )
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_raw(args.csv)
    include_demo = not args.voice_only
    x, y, groups, feature_names = split_xy(df, include_demographics=include_demo)

    n_patients = int(len(set(groups.tolist())))
    n_diabetes_patients = int(len({g for g, label in zip(groups, y) if label == 1}))

    print(f"rows={len(df)} patients={n_patients} features={len(feature_names)}")
    print(f"include_demographics={include_demo}")

    scores = {}
    for name, model in build_models().items():
        result = evaluate(model, x, y, groups)
        scores[name] = result
        print(
            f"{name:6} bal_acc={fmt(result['balanced_accuracy'], result['balanced_accuracy_std'])} "
            f"auc={fmt(result['auc'], result['auc_std'])} "
            f"sens={fmt(result['sensitivity'], result['sensitivity_std'])} "
            f"spec={fmt(result['specificity'], result['specificity_std'])}"
        )

    selection_metric = "balanced_accuracy"
    best_name = max(scores, key=lambda n: scores[n][selection_metric])
    winner = build_models()[best_name]
    winner.fit(x, y)
    for old in MODELS_DIR.glob("mvp_*.joblib"):
        old.unlink()
    model_path = MODELS_DIR / f"mvp_{best_name}.joblib"
    joblib.dump(
        {
            "model": winner,
            "feature_names": feature_names,
            "include_demographics": include_demo,
            "dataset": str(args.csv.name),
            "selection_metric": selection_metric,
        },
        model_path,
    )

    payload = {
        "dataset": args.csv.name,
        "n_rows": int(len(df)),
        "n_patients": n_patients,
        "n_diabetes_patients": n_diabetes_patients,
        "n_features": len(feature_names),
        "include_demographics": include_demo,
        "selection_metric": selection_metric,
        "best_model": best_name,
        "models": scores,
    }
    (MODELS_DIR / "metrics.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    write_report(payload, REPORTS_DIR / "mvp_baseline_metrics.md")
    print(f"saved {model_path}")
    print(f"report {REPORTS_DIR / 'mvp_baseline_metrics.md'}")


if __name__ == "__main__":
    main()
