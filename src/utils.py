"""
Shared helpers for the model training pipelines (train_*.py).
Every model uses the same features, the same train/test split and the same evaluation,
so their results can be compared directly.
"""

import pandas as pd
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    precision_score, recall_score, f1_score,
)


RANDOM_STATE:int = 67
TEST_SIZE:float = 0.2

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
