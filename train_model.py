"""
train_model.py
--------------
Trains a Random Forest Classifier on the synthetic habit dataset.
Run this after generate_data.py.

Outputs:
  - model.pkl  (trained pipeline saved with joblib)
  - Console metrics: accuracy, confusion matrix, classification report
"""

import os
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.compose import ColumnTransformer

# ── File paths ───────────────────────────────────────────────────────────────
DATA_FILE  = "habit_data.csv"
MODEL_FILE = "model.pkl"

# ── Feature columns used for training ────────────────────────────────────────
CATEGORICAL_COLS = ["habit_name", "mood"]
NUMERIC_COLS = [
    "target_count", "completed_count", "sleep_hours", "screen_time",
    "stress_level", "energy_level", "previous_streak",
    "weekday", "exercise_done", "water_intake",
]
TARGET_COL = "success_today"


def load_data(filepath: str) -> pd.DataFrame:
    """Load CSV and do basic sanity checks."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"'{filepath}' not found. Please run generate_data.py first."
        )
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} rows from {filepath}")
    return df


def preprocess(df: pd.DataFrame):
    """
    Split data into features (X) and target (y).
    Return X (raw DataFrame) and y (Series).
    """
    X = df[CATEGORICAL_COLS + NUMERIC_COLS].copy()
    y = df[TARGET_COL].astype(int)
    return X, y


def build_pipeline() -> Pipeline:
    """
    Build an sklearn Pipeline with:
      1. ColumnTransformer – OrdinalEncoder for categoricals, passthrough for numerics
      2. RandomForestClassifier
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
             CATEGORICAL_COLS),
            ("num", "passthrough", NUMERIC_COLS),
        ]
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=150,
            max_depth=10,
            min_samples_leaf=4,
            random_state=42,
            class_weight="balanced",
        )),
    ])
    return pipeline


def train_and_evaluate():
    """Full training + evaluation workflow."""
    # 1. Load
    df = load_data(DATA_FILE)

    # 2. Preprocess
    X, y = preprocess(df)

    # 3. Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train size: {len(X_train)}  |  Test size: {len(X_test)}")

    # 4. Build & fit pipeline
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    print("Model trained ✅")

    # 5. Evaluate
    y_pred = pipeline.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)

    print("\n" + "="*50)
    print(f"  Accuracy : {acc:.4f} ({acc*100:.2f}%)")
    print("="*50)

    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Failure (0)", "Success (1)"]))

    # 6. Feature importance (informational)
    rf_model   = pipeline.named_steps["classifier"]
    all_cols   = CATEGORICAL_COLS + NUMERIC_COLS
    importances = pd.Series(rf_model.feature_importances_, index=all_cols)
    print("\nTop 5 Feature Importances:")
    print(importances.sort_values(ascending=False).head(5).to_string())

    # 7. Save pipeline
    joblib.dump(pipeline, MODEL_FILE)
    print(f"\n✅  Model saved to '{MODEL_FILE}'")

    return pipeline


if __name__ == "__main__":
    train_and_evaluate()
