"""
Training pipeline for predicting maintenance_required.

Model: XGBoost (gradient boosted trees).

Why the model is built this way (findings from the EDA):
- The label is driven by single-feature thresholds (temperature > 90 or |vibration| > 80
  always means maintenance) with no interactions between features. Shallow trees
  (depth 1-3) capture exactly that; the previous depth-6 trees mostly fitted noise
  (CV PR AUC 0.603 -> 0.613 when made shallow).
- XGBoost handles missing values itself: at every split it learns which branch missing
  temperatures should go down. So temperatures are NOT imputed (no leakage, and the
  "missing may hide a high reading" signal is kept).
- machine_id carries no signal, so it is left out by default.
- Hyperparameters are chosen by cross-validated PR AUC, and the decision threshold by
  cross-validated MCC, both on the training set only; the test set is used once.

Usage (from the repository root):
    python src/train_xgboost.py                          # tuned model (default)
    python src/train_xgboost.py --no-tune                # single fit with the defaults
    python src/train_xgboost.py --threshold-metric f1
    python src/train_xgboost.py --help
"""

import argparse
from dataclasses import dataclass, field

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

import data_pipeline
import utils as u


@dataclass
class XGBConfig:
    """All settings for the XGBoost pipeline, in one place."""

    # --- features ---
    numeric_features: list[str] = field(default_factory=lambda: list(data_pipeline.LIST_NUMERIC_FEATURES))
    # Empty by default: machine_id has no predictive signal.
    categorical_features: list[str] = field(default_factory=list)

    # --- classifier (defaults = best values found by the grid below) ---
    n_estimators: int = 200
    max_depth: int = 3              # shallow: the signal is per-feature thresholds
    learning_rate: float = 0.05
    min_child_weight: float = 1.0
    subsample: float = 1.0
    colsample_bytree: float = 1.0
    reg_lambda: float = 1.0
    balance_classes: bool = True    # scale_pos_weight = negatives / positives (~4)
    xgb_n_jobs: int = 1             # threads per model; parallelism comes from the CV below

    # --- tuning (cross-validation on the training set only) ---
    tune: bool = True
    param_grid: dict = field(default_factory=lambda: {
        "clf__max_depth": [1, 2, 3],
        "clf__learning_rate": [0.05, 0.1],
        "clf__n_estimators": [200, 400],
    })
    tune_scoring: str = "average_precision"  # = PR AUC
    threshold_metric: str | None = "mcc"     # key of utils.THRESHOLD_SCORERS; None keeps 0.5
    cv_folds: int = 5
    n_jobs: int = -1
    random_state: int = u.RANDOM_STATE


def build_preprocessor(config: XGBConfig) -> ColumnTransformer:
    """Pass numeric columns through (NaN kept for XGBoost); one-hot encode categorical columns."""
    # Trees split on thresholds, so numeric columns do not need scaling.
    transformers = [("num", "passthrough", config.numeric_features)]
    if config.categorical_features:
        # Dense output on purpose: XGBoost reads the absent cells of a sparse matrix as
        # "missing" rather than 0, which would also hit genuine 0.0 sensor readings.
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), config.categorical_features)
        )
    return ColumnTransformer(transformers)


def build_xgboost_model(config: XGBConfig | None = None, scale_pos_weight: float = 1.0) -> Pipeline:
    """Preprocessing followed by an XGBoost classifier, as one sklearn Pipeline."""
    config = config or XGBConfig()
    clf = XGBClassifier(
        n_estimators=config.n_estimators,
        max_depth=config.max_depth,
        learning_rate=config.learning_rate,
        min_child_weight=config.min_child_weight,
        subsample=config.subsample,
        colsample_bytree=config.colsample_bytree,
        reg_lambda=config.reg_lambda,
        scale_pos_weight=scale_pos_weight,  # XGBoost's version of class_weight="balanced"
        eval_metric="aucpr",
        n_jobs=config.xgb_n_jobs,
        random_state=config.random_state,
    )
    return Pipeline([("preprocess", build_preprocessor(config)), ("clf", clf)])


def fit_model(config: XGBConfig, X_train: pd.DataFrame, y_train: pd.Series) -> BaseEstimator:
    """Fit the pipeline. With config.tune, search hyperparameters, then tune the decision threshold."""
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum() if config.balance_classes else 1.0
    return u.tune_and_fit(
        build_xgboost_model(config, scale_pos_weight), X_train, y_train,
        param_grid=config.param_grid if config.tune else None,
        tune_scoring=config.tune_scoring,
        threshold_metric=config.threshold_metric,
        cv_folds=config.cv_folds,
        n_jobs=config.n_jobs,
        random_state=config.random_state,
    )


def run_train(config: XGBConfig | None = None) -> BaseEstimator:
    """Load the data, fit the model and print its test-set evaluation."""
    config = config or XGBConfig()
    # impute=False: XGBoost handles missing values natively.
    X_train, X_test, y_train, y_test = data_pipeline.load_train_test(impute=False)

    model = fit_model(config, X_train, y_train)

    u.evaluate(model, X_test, y_test, name="XGBoost")
    return model


def parse_args(argv: list[str] | None = None) -> XGBConfig:
    """Build an XGBConfig from command-line options (unset options keep their defaults)."""
    defaults = XGBConfig()
    p = argparse.ArgumentParser(description="Train the XGBoost maintenance model.")
    p.add_argument("--no-tune", action="store_true", help="skip the hyperparameter grid search")
    p.add_argument("--max-depth", type=int, default=defaults.max_depth)
    p.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    p.add_argument("--n-estimators", type=int, default=defaults.n_estimators)
    p.add_argument("--threshold-metric", default=defaults.threshold_metric,
                   choices=[*u.THRESHOLD_SCORERS, "none"],
                   help="metric used to tune the decision threshold; 'none' keeps 0.5")
    p.add_argument("--use-machine-id", action="store_true", help="one-hot encode machine_id as a feature")
    p.add_argument("--cv-folds", type=int, default=defaults.cv_folds)
    a = p.parse_args(argv)

    return XGBConfig(
        tune=not a.no_tune,
        max_depth=a.max_depth,
        learning_rate=a.learning_rate,
        n_estimators=a.n_estimators,
        threshold_metric=None if a.threshold_metric == "none" else a.threshold_metric,
        categorical_features=list(data_pipeline.LIST_CATEGORICAL_FEATURES) if a.use_machine_id else [],
        cv_folds=a.cv_folds,
    )


if __name__ == "__main__":
    model = run_train(parse_args())
