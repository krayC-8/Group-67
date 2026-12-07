"""
Shared helpers for the model training pipelines (train_*.py).
Every model uses the same features, the same train/test split and the same evaluation,
so their results can be compared directly.
"""

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, average_precision_score,
    precision_score, recall_score, f1_score, fbeta_score,
    matthews_corrcoef, balanced_accuracy_score, make_scorer,
)
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, StratifiedKFold, TunedThresholdClassifierCV
from sklearn.pipeline import Pipeline


RANDOM_STATE:int = 67
TEST_SIZE:float = 0.2

# Metrics the decision threshold can be tuned for. Short names map to sklearn scorers.
# Precision and recall pull in opposite directions, so the choice is a trade-off:
#   mcc / f1 / balanced_accuracy -> balanced alerts (few false alarms)
#   f2                           -> recall-heavy (catch more cases, accept more false alarms)
# Note: on this dataset only ~41% of maintenance cases show up in the sensors, so f2 /
# recall push the threshold so low that almost every row is flagged (MCC ~0).
THRESHOLD_SCORERS = {
    "mcc":               "matthews_corrcoef",
    "f1":                "f1",
    "f2":                make_scorer(fbeta_score, beta=2),
    "balanced_accuracy": "balanced_accuracy",
    "recall":            "recall",
    "precision":         "precision",
}


def tune_and_fit(
    model:BaseEstimator,
    X:pd.DataFrame,
    y:pd.Series,
    param_grid:dict|None=None,
    tune_scoring:str="average_precision",
    threshold_metric:str|None="mcc",
    cv_folds:int=5,
    n_jobs:int=-1,
    random_state:int=RANDOM_STATE,
) -> BaseEstimator:
    """Fit a classifier using the training data only:
    1. if param_grid is given, pick hyperparameters by cross-validated tune_scoring;
    2. if threshold_metric is given, pick the decision threshold that maximises it on
       out-of-fold predictions (a key of THRESHOLD_SCORERS), then refit on all of X.
    """
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    if param_grid:
        search = GridSearchCV(model, param_grid, scoring=tune_scoring, cv=cv, n_jobs=n_jobs)
        search.fit(X, y)
        print(f"Best params (CV {tune_scoring} = {search.best_score_:.3f}): {search.best_params_}")
        model = search.best_estimator_
    else:
        model.fit(X, y)

    if threshold_metric:
        model = TunedThresholdClassifierCV(
            model, scoring=THRESHOLD_SCORERS[threshold_metric], cv=cv, n_jobs=n_jobs
        )
        model.fit(X, y)
        print(f"Tuned decision threshold (CV {threshold_metric} = {model.best_score_:.3f}): {model.best_threshold_:.3f}")

    return model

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

def find_pipeline(model:BaseEstimator) -> Pipeline:
    """Return the fitted preprocess+clf Pipeline, whether `model` is the pipeline itself or a
    wrapper from tune_and_fit (e.g. TunedThresholdClassifierCV)."""
    if isinstance(model, Pipeline):
        return model
    # Fitted attributes first: TunedThresholdClassifierCV.estimator is the unfitted original.
    for attr in ("best_estimator_", "estimator_", "estimator", "base_estimator"):
        inner = getattr(model, attr, None)
        if isinstance(inner, Pipeline):
            return inner
    raise TypeError("Could not locate the Pipeline inside the fitted model")

def report_permutation_importance(
    model:BaseEstimator,
    X:pd.DataFrame,
    y:pd.Series,
    scoring:str="average_precision",
    n_repeats:int=5,
    random_state:int=RANDOM_STATE,
) -> pd.DataFrame:
    """Print and return the drop in `scoring` when each input column is shuffled.

    Works on the raw input columns, so it applies to any model regardless of its
    preprocessing (engineered columns share the score of the column they come from).
    """
    perm = permutation_importance(
        model, X, y, scoring=scoring, n_repeats=n_repeats, random_state=random_state, n_jobs=1,
    )
    perm_df = pd.DataFrame(
        {"perm_mean": perm.importances_mean, "perm_std": perm.importances_std}, index=X.columns,
    ).sort_values("perm_mean", ascending=False)

    print(f"\nPermutation importance (drop in test {scoring}, per input column):")
    print(perm_df.round(4).to_string())
    return perm_df
