from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
DEFAULT_CSV = RAW_DIR / "voice_diabetes_515.csv"

DEMO_COLS = ["Patient_ID", "AGE(in years)", "GENDER", "BMI", "BSL", "label"]
ID_COL = "Patient_ID"
LABEL_COL = "label"
AGE_COL = "AGE(in years)"


def load_raw(path: Path | None = None) -> pd.DataFrame:
    csv_path = path or DEFAULT_CSV
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Missing {csv_path}. Download the Kaggle dataset into modeling/data/raw/."
        )
    df = pd.read_csv(csv_path)
    required = {ID_COL, LABEL_COL, AGE_COL, "GENDER", "BMI"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing columns: {sorted(missing)}")
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in DEMO_COLS]


def split_xy(df: pd.DataFrame, include_demographics: bool = True):
    voice_cols = feature_columns(df)
    if include_demographics:
        x_cols = voice_cols + [AGE_COL, "GENDER", "BMI"]
    else:
        x_cols = voice_cols
    x = df[x_cols].to_numpy(dtype=float)
    y = df[LABEL_COL].to_numpy(dtype=int)
    groups = df[ID_COL].to_numpy()
    return x, y, groups, x_cols
