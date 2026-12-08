"""
Shared helpers for the model training pipelines (train_*.py).
Every model uses the same features, the same train/test split and the same evaluation
(see evaluate.py), so their results can be compared directly.

Contents:
    THRESHOLD_SCORERS, error_cost()   metrics the decision threshold can be tuned for
    make_cv(), tune_and_fit()         two-stage tuning on time-ordered folds
    find_pipeline(), model_path(), save_model(), load_model()   model access and I/O
"""

import os

import joblib
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.metrics import confusion_matrix, fbeta_score, make_scorer
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, TunedThresholdClassifierCV
from sklearn.pipeline import Pipeline

import config as cfg


def error_cost(y_true, y_pred) -> float:
    """Average cost per reading of the errors in y_pred, using the costs in config.py:
    each missed failure costs cfg.COST_MISSED_FAILURE, each false alarm cfg.COST_FALSE_ALARM."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return (fn * cfg.COST_MISSED_FAILURE + fp * cfg.COST_FALSE_ALARM) / len(y_true)


# Metrics the decision threshold can be tuned for. Short names map to sklearn scorers.
# Precision and recall pull in opposite directions, so the choice is a trade-off:
#   mcc / f1 / balanced_accuracy -> balanced alerts (few false alarms)
#   f2                           -> recall-heavy (catch more cases, accept more false alarms)
#   cost                         -> lowest business cost, from the error costs in config.py
# Note: on this dataset only ~41% of maintenance cases show up in the sensors, so f2 /
# recall push the threshold so low that almost every row is flagged (MCC ~0).
THRESHOLD_SCORERS = {
    "mcc":               "matthews_corrcoef",
    "f1":                "f1",
    "f2":                make_scorer(fbeta_score, beta=2),
    "balanced_accuracy": "balanced_accuracy",
    "recall":            "recall",
    "precision":         "precision",
    # greater_is_better=False: sklearn maximises the negated cost, i.e. minimises the cost.
    "cost":              make_scorer(error_cost, greater_is_better=False),
}


def make_cv(cv_folds:int=5) -> TimeSeriesSplit:
    """Time-ordered cross-validation folds: each fold trains on earlier readings and
    validates on the readings right after them, never on the past.

    This matches the chronological train/test split (data_pipeline.chronological_split), so
    tuning is validated the same way the final model is tested. It relies on the training
    rows being in time order, which chronological_split guarantees. Use it for every CV
    on the training set (training scripts and report scripts alike) so they agree.
    """
    return TimeSeriesSplit(n_splits=cv_folds)


def tune_and_fit(
    model:BaseEstimator,
    X:pd.DataFrame,
    y:pd.Series,
    param_grid:dict|None=None,
    tune_scoring:str="average_precision",
    threshold_metric:str|None="mcc",
    cv_folds:int=5,
    n_jobs:int=-1,
) -> BaseEstimator:
    """Fit a classifier using the training data only:
    1. if param_grid is given, pick hyperparameters by cross-validated tune_scoring;
    2. if threshold_metric is given, pick the decision threshold that maximises it on
       out-of-fold predictions (a key of THRESHOLD_SCORERS), then refit on all of X.

    Args:
        model: Unfitted estimator, normally a preprocess+clf Pipeline. It must support
            predict_proba (or decision_function) for threshold tuning to work.
        X, y: Training features and binary target. Never pass test data here.
        param_grid: GridSearchCV grid. For a Pipeline, keys use the step prefix,
            e.g. {"clf__max_depth": [3, 6]}. None or {} skips the search.
        tune_scoring: sklearn scorer name used to rank hyperparameter settings.
            The default, average_precision (PR AUC), is threshold-free and suits the
            imbalanced target.
        threshold_metric: Key of THRESHOLD_SCORERS to tune the decision threshold for.
            None keeps the default 0.5 cut-off.
        cv_folds: Number of time-ordered folds (make_cv) for both the grid search and the
            threshold tuning. X must be in chronological order.
        n_jobs: Parallel jobs for the CV fits (-1 = all cores).

    Returns:
        The fitted model: a TunedThresholdClassifierCV wrapping the (best) estimator if
        threshold_metric is set, otherwise the fitted estimator itself. Use
        find_pipeline() to get at the inner Pipeline.
    """
    # The same time-ordered folds are used for both stages, so each stage sees the same splits.
    cv = make_cv(cv_folds)

    # Stage 1: hyperparameters. GridSearchCV refits the best setting on all of X.
    if param_grid:
        search = GridSearchCV(model, param_grid, scoring=tune_scoring, cv=cv, n_jobs=n_jobs)
        search.fit(X, y)
        print(f"Best params (CV {tune_scoring} = {search.best_score_:.3f}): {search.best_params_}")
        model = search.best_estimator_
    else:
        model.fit(X, y)

    # Stage 2: decision threshold. The wrapper clones the model, collects out-of-fold
    # probabilities, picks the cut-off that maximises threshold_metric, then refits on all of X.
    if threshold_metric:
        model = TunedThresholdClassifierCV(
            model, scoring=THRESHOLD_SCORERS[threshold_metric], cv=cv, n_jobs=n_jobs
        )
        model.fit(X, y)
        print(f"Tuned decision threshold (CV {threshold_metric} = {model.best_score_:.3f}): {model.best_threshold_:.3f}")

    return model

def find_pipeline(model:BaseEstimator) -> Pipeline:
    """Return the fitted preprocess+clf Pipeline, whether `model` is the pipeline itself or a
    wrapper from tune_and_fit (e.g. TunedThresholdClassifierCV).

    Use this when you need the pipeline's internals, such as the preprocessor's output
    feature names or the classifier's own importances (see train_xgboost.report_gain_importance).

    Args:
        model: A fitted Pipeline, or a fitted sklearn meta-estimator wrapping one.

    Returns:
        The fitted Pipeline inside `model`.

    Raises:
        TypeError: if no Pipeline is found in any of the attributes checked. Only one level
            of wrapping is searched.
    """
    if isinstance(model, Pipeline):
        return model
    # Fitted attributes first: TunedThresholdClassifierCV.estimator is the unfitted original.
    for attr in ("best_estimator_", "estimator_", "estimator", "base_estimator"):
        inner = getattr(model, attr, None)
        if isinstance(inner, Pipeline):
            return inner
    raise TypeError("Could not locate the Pipeline inside the fitted model")


def model_path(name:str) -> str:
    """Path of the saved model file for a display name in cfg.MODEL_FILES (e.g. "XGBoost")."""
    return os.path.join(cfg.MODEL_DIR, cfg.MODEL_FILES[name])


def save_model(model:BaseEstimator, path:str) -> None:
    """Save a fitted model (including any tuned-threshold wrapper) with joblib.

    Load it back with load_model(). The file only loads with compatible versions of
    scikit-learn / xgboost, so retrain after upgrading them.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    # compress=3 keeps the random forest file small (about 11 MB; GitHub refuses files over
    # 100 MB) and still saves and loads in about a second.
    joblib.dump(model, path, compress=3)
    print(f"Model saved to {path}")


def load_model(path:str) -> BaseEstimator:
    """Load a model saved by save_model(). Raises FileNotFoundError if it was never trained."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"No saved model at {path}: run the matching train_*.py script first.")
    return joblib.load(path)
