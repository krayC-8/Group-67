import pandas as pd
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, average_precision_score,
    precision_score, recall_score, f1_score, fbeta_score,
    matthews_corrcoef, balanced_accuracy_score,
)


def evaluate(model, X:pd.DataFrame, y:pd.Series, name:str="model") -> dict:
    """Print classification metrics for a fitted model and return the headline numbers."""
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]

    print(f"=== {name}: test set ===")
    print("Confusion matrix (rows = actual, cols = predicted):")
    print(confusion_matrix(y, pred))
    print(classification_report(y, pred, digits=3))

    scores = {
        # Threshold-free: how well the predicted probabilities rank maintenance cases.
        "pr_auc":            average_precision_score(y, proba),
        "roc_auc":           roc_auc_score(y, proba),
        # At the model's decision threshold, for the maintenance (positive) class.
        "recall":            recall_score(y, pred),
        "precision":         precision_score(y, pred, zero_division=0),
        "f1":                f1_score(y, pred),
        "f2":                fbeta_score(y, pred, beta=2),  # recall weighted 2x
        "mcc":               matthews_corrcoef(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
    }
    for metric, value in scores.items():
        print(f"{metric:<18} {value:.3f}")

    return {"model": name, **scores}
