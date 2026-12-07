"""
Shared evaluation helpers for the model scripts (train_*.py, xgboost_report.py).
Everything here measures an already fitted model, normally on the held-out test set.
Training and tuning helpers live in utils.py.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, average_precision_score,
    precision_score, recall_score, f1_score, fbeta_score,
    matthews_corrcoef, balanced_accuracy_score,
)

import config as cfg


def evaluate(model, X:pd.DataFrame, y:pd.Series, name:str="model") -> dict:
    """Print classification metrics for a fitted model and return the headline numbers.

    Every train_*.py script calls this on the same test set, so the returned dicts can be
    put side by side (e.g. pd.DataFrame([evaluate(...), evaluate(...)])) to compare models.

    Args:
        model: Fitted binary classifier with predict and predict_proba. If it is a
            TunedThresholdClassifierCV, predict uses the tuned threshold; otherwise 0.5.
        X, y: Held-out features and the true 0/1 labels (1 = maintenance needed).
        name: Label used in the printed header and stored under the "model" key.

    Returns:
        {"model": name, ...} plus the scores: pr_auc and roc_auc (threshold-free, from the
        probabilities) and recall, precision, f1, f2, mcc, balanced_accuracy (from the
        hard predictions at the model's decision threshold).
    """
    pred = model.predict(X)                   # hard 0/1 labels at the model's threshold
    proba = model.predict_proba(X)[:, 1]      # probability of the positive (maintenance) class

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


def scores_at(y:pd.Series, proba:np.ndarray, threshold:float) -> dict:
    """Score the predictions you get by flagging every row with proba >= threshold.

    Useful for comparing cut-offs on the same model (e.g. the tuned threshold vs the default
    0.5) or for sweeping a grid of thresholds to plot the precision/recall trade-off.

    Args:
        y: True 0/1 labels.
        proba: Predicted probability of the positive class, e.g. model.predict_proba(X)[:, 1].
        threshold: Cut-off. Rows at or above it are predicted positive.

    Returns:
        {"threshold", "precision", "recall", "f1", "mcc", "flagged"}, where flagged is the
        number of rows predicted positive (how many alerts the cut-off would raise).
    """
    pred = (proba >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "mcc": matthews_corrcoef(y, pred),
        "flagged": int(pred.sum()),
    }


def report_permutation_importance(
    model:BaseEstimator,
    X:pd.DataFrame,
    y:pd.Series,
    scoring:str="average_precision",
    n_repeats:int=5,
    random_state:int=cfg.RANDOM_STATE,
) -> pd.DataFrame:
    """Print and return the drop in `scoring` when each input column is shuffled.

    Works on the raw input columns, so it applies to any model regardless of its
    preprocessing (engineered columns share the score of the column they come from).

    Args:
        model: Fitted model, or a wrapper such as TunedThresholdClassifierCV; it is called
            end to end, so preprocessing is included.
        X, y: Held-out data to measure on, normally the test set. On training data the
            scores show what the model memorised rather than what generalises.
        scoring: sklearn scorer name. Use a threshold-free metric (the default,
            average_precision) so the result does not depend on the tuned cut-off.
        n_repeats: Shuffles per column. The score drop is averaged over these.
        random_state: Seed for the shuffles.

    Returns:
        DataFrame indexed by input column with perm_mean (average score drop) and perm_std,
        sorted most important first. A value near 0 (or negative) means the model does not
        need that column.
    """
    # n_jobs=1: the model may already use all cores internally (e.g. XGBoost, n_jobs=-1),
    # and nesting parallel jobs would oversubscribe the CPU.
    perm = permutation_importance(
        model, X, y, scoring=scoring, n_repeats=n_repeats, random_state=random_state, n_jobs=1,
    )
    perm_df = pd.DataFrame(
        {"perm_mean": perm.importances_mean, "perm_std": perm.importances_std}, index=X.columns,
    ).sort_values("perm_mean", ascending=False)

    print(f"\nPermutation importance (drop in test {scoring}, per input column):")
    print(perm_df.round(4).to_string())
    return perm_df
