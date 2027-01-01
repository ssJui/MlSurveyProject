"""
Data loading, verification, encoding, and splitting utilities.

Matches Section 5.1 & 5.2 of Malik & Jothimani (2024):
- Dataset: UCI Student Performance (Portuguese language course, student-por.csv)
- 649 instances (students), 33 features, 0 missing values
- Nominal/binary attributes converted using sklearn.preprocessing.LabelEncoder
- 70:30 train-test split

Note on missing paper detail:
The paper states binary classification (Pass/Fail) and lists G3 (0-20) as the
final grade, but does not explicitly state the numeric threshold. We use the
standard Portuguese secondary-school pass threshold G3 >= 10 (Cortez & Silva,
2008): 1 = Pass (549 students, 84.6%), 0 = Fail (100 students, 15.4%).
"""

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Exact 10 features reported by Table 9 of Malik & Jothimani (2024) for FeatureX,
# mapped to the canonical column names in UCI student-por.csv.
PAPER_TABLE9_FEATURES: Dict[str, List[str]] = {
    # Table 9 lists 20 entries for CHI and FI, but 'reason' appears twice -> 19 unique.
    "CHI_Table9": [
        "higher", "goout", "Medu", "studytime", "absences", "reason", "Dalc",
        "health", "Fjob", "G1", "G2", "Fedu", "Walc", "schoolsup", "failures",
        "famsize", "activities", "famsup", "nursery",
    ],
    "FI_Table9": [
        "higher", "goout", "Medu", "studytime", "absences", "reason", "Dalc",
        "health", "Fjob", "G1", "G2", "Fedu", "Walc", "schoolsup", "failures",
        "famsize", "activities", "famsup", "nursery",
    ],
    "RFE_Table9": [
        "higher", "goout", "Medu", "studytime", "absences", "reason", "Dalc",
        "health", "Fjob", "G1", "G2", "Fedu", "Walc", "schoolsup",
    ],
    "CHI_FI_RFE_FT_Table9": [
        "higher", "goout", "Medu", "studytime", "absences", "reason", "Dalc",
        "health", "Fjob", "G1", "G2", "Fedu", "Walc", "schoolsup", "failures",
    ],
    "FeatureX_Table9": [
        "G2", "G1", "Medu", "higher", "Fedu", "studytime",
        "romantic", "reason", "failures", "absences",
    ],
}

PASS_THRESHOLD = 10


def load_raw_dataset(csv_path: str | Path = "data/student-por.csv") -> pd.DataFrame:
    """Load the UCI Portuguese Student Performance dataset and verify integrity."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{csv_path}'. Download student-por.csv from "
            "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
        )
    df = pd.read_csv(csv_path, sep=";")
    if df.shape != (649, 33):
        raise ValueError(
            f"Expected shape (649, 33) for student-por.csv, got {df.shape}."
        )
    missing = int(df.isna().sum().sum())
    if missing != 0:
        raise ValueError(f"Expected 0 missing values, found {missing}.")
    return df


def preprocess_dataset(
    df: pd.DataFrame,
    pass_threshold: int = PASS_THRESHOLD,
    include_prior_grades: bool = True,
) -> Tuple[pd.DataFrame, pd.Series, Dict[str, LabelEncoder]]:
    """
    Encode nominal/binary columns with LabelEncoder and binarize target G3.

    Returns:
        X: encoded feature DataFrame (32 cols if include_prior_grades else 30)
        y: binary Series (1 = Pass if G3 >= pass_threshold else 0 = Fail)
        encoders: dict mapping column name to fitted LabelEncoder
    """
    work_df = df.copy()
    y = (work_df["G3"] >= pass_threshold).astype(int)
    y.name = "passed"

    drop_cols = ["G3"]
    if not include_prior_grades:
        drop_cols.extend(["G1", "G2"])

    X = work_df.drop(columns=drop_cols)
    encoders: Dict[str, LabelEncoder] = {}

    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str)).astype(int)
            encoders[col] = le

    return X, y, encoders


def split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.30,
    random_state: int = 42,
    stratify: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform the paper's 70:30 train-test split."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y if stratify else None,
    )


def get_dataset_summary(df: pd.DataFrame, pass_threshold: int = PASS_THRESHOLD) -> Dict:
    """Return structured metadata summary for reporting and verification."""
    y = (df["G3"] >= pass_threshold).astype(int)
    categorical_cols = [
        c for c in df.columns
        if c != "G3" and not pd.api.types.is_numeric_dtype(df[c])
    ]
    numeric_cols = [c for c in df.columns if c != "G3" and c not in categorical_cols]
    return {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "n_features_excluding_target": int(df.shape[1] - 1),
        "n_categorical_features": len(categorical_cols),
        "n_numeric_features": len(numeric_cols),
        "categorical_columns": categorical_cols,
        "numeric_columns": numeric_cols,
        "missing_values": int(df.isna().sum().sum()),
        "schools": {str(k): int(v) for k, v in df["school"].value_counts().to_dict().items()},
        "g3_min": int(df["G3"].min()),
        "g3_max": int(df["G3"].max()),
        "g3_mean": float(df["G3"].mean()),
        "g3_std": float(df["G3"].std()),
        "pass_threshold": pass_threshold,
        "n_pass": int((y == 1).sum()),
        "n_fail": int((y == 0).sum()),
        "pass_rate": float((y == 1).mean()),
    }
