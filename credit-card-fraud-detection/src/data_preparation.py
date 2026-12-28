from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = "Class"
RANDOM_STATE = 42

def load_and_prepare_data(csv_path: str):
    """Load Kaggle data, clean records, engineer a feature, and split data."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Download creditcard.csv from Kaggle "
            "and place it in the project's data/ folder."
        )

    df = pd.read_csv(path)
    required = {"Time", "Amount", TARGET}
    missing_columns = required.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")

    initial_rows = len(df)
    df = df.drop_duplicates().copy()
    duplicates_removed = initial_rows - len(df)

    # Median imputation is applied to numeric predictors. The public dataset
    # normally has no missing values, but this keeps the workflow robust.
    feature_columns = [c for c in df.columns if c != TARGET]
    for column in feature_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")
        df[column] = df[column].replace([np.inf, -np.inf], np.nan)
        df[column] = df[column].fillna(df[column].median())

    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=[TARGET])
    df[TARGET] = df[TARGET].astype(int)
    df = df[df[TARGET].isin([0, 1])].copy()

    # Amount is strongly right-skewed; log1p compresses its scale.
    df["Amount_log1p"] = np.log1p(df["Amount"].clip(lower=0))

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    if y.nunique() != 2:
        raise ValueError("The target must contain both classes 0 and 1.")
    if y.value_counts().min() < 2:
        raise ValueError("At least two examples of each target class are required.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    summary = {
        "rows_after_cleaning": len(df),
        "duplicates_removed": duplicates_removed,
        "fraud_count": int((y == 1).sum()),
        "genuine_count": int((y == 0).sum()),
        "feature_count": X.shape[1],
    }
    return X_train, X_test, y_train, y_test, summary
