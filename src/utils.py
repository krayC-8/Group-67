"""
Shared helpers for the model training pipelines (train_*.py).
Every model uses the same features, the same train/test split and the same evaluation,
so their results can be compared directly.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    precision_score, recall_score, f1_score,
)

from clean import run_clean, run_feature_label_split

RANDOM_STATE:int = 67
TEST_SIZE:float = 0.2
LABEL_COLUMN:str = "maintenance_required"

# Columns used by the models. Anything not listed here (e.g. timestamp) is dropped.
LIST_NUMERIC_FEATURES = [
    "temperature",
    "vibration",
    "humidity",
    "pressure",
    "energy_consumption",
]
LIST_CATEGORICAL_FEATURES = [
    "machine_id",
]


def load_train_test() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Clean the raw data, select the model features and return X_train, X_test, y_train, y_test."""
    d = run_clean()
    features, labels = run_feature_label_split(d)
    X = features[LIST_NUMERIC_FEATURES + LIST_CATEGORICAL_FEATURES]
    # 0/1 ints rather than bools: XGBoost expects integer class labels.
    y = labels[LABEL_COLUMN].astype(int)

    # stratify keeps the same maintenance/no-maintenance ratio in train and test.
    return train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )


def evaluate(model, X:pd.DataFrame, y:pd.Series, name:str="model") -> dict:
    """Print classification metrics for a fitted model and return the headline numbers."""
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]

    print(f"=== {name}: test set ===")
    print("Confusion matrix (rows = actual, cols = predicted):")
    print(confusion_matrix(y, pred))
    print(classification_report(y, pred, digits=3))
    roc_auc = roc_auc_score(y, proba)
    print(f"ROC AUC: {roc_auc:.3f}")

    return {
        "model":     name,
        "precision": precision_score(y, pred),
        "recall":    recall_score(y, pred),
        "f1":        f1_score(y, pred),
        "roc_auc":   roc_auc,
    }
