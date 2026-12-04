import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score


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
