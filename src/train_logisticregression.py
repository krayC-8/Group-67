"""
Training pipeline for predicting maintenance_required.

Model: logistic regression.

Why the model is built this way (findings from the EDA):
- The label does not rise steadily with the sensor readings. It jumps to 100% once
  temperature goes above 90 or |vibration| above 80, and is flat below that. A plain
  logistic regression can only draw a straight line through each feature, so it misses
  this. Spline features let it learn a curved (here: step-shaped) effect per feature,
  while the model stays linear and easy to explain.
- About 14% of temperature readings are missing, and a missing reading is slightly more
  likely to need maintenance (it may hide a high reading). data_pipeline adds the
  temperature_missing flag; this pipeline median-imputes the missing values *after* the
  train/test split, so the median comes from the training rows only.
- machine_id carries no signal (every machine has a ~20% maintenance rate), so it is
  left out by default: 50 one-hot columns of noise only add variance.
- An alert system cares about catching maintenance cases, not about the default 0.5
  cut-off, so the decision threshold is tuned with cross-validation on the training set.
  The default target is MCC, which is only high when both classes are predicted well;
  see utils.THRESHOLD_SCORERS for the alternatives (e.g. f2 for a recall-heavy alert).

Usage (from the repository root):
    python src/train_logisticregression.py                 # tuned model (default)
    python src/train_logisticregression.py --no-tune       # single fit with the defaults
    python src/train_logisticregression.py --n-knots 10 --threshold-metric f2
    python src/train_logisticregression.py --no-save       # do not overwrite the saved model
    python src/train_logisticregression.py --help

The fitted model is saved to saved_model/logistic_regression.joblib (see config.MODEL_FILES),
so `python src/evaluate.py` can compare it with the other models without retraining.
"""

import argparse
from dataclasses import dataclass, field

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

import config as cfg
import data_pipeline
import evaluate
import utils as u


@dataclass
class LogRegConfig:
    """All settings for the logistic regression pipeline, in one place."""

    # --- features ---
    numeric_features: list[str] = field(default_factory=lambda: list(cfg.LIST_NUMERIC_FEATURES))
    # Empty by default: machine_id has no predictive signal (see module docstring).
    categorical_features: list[str] = field(default_factory=list)

    # --- preprocessing ---
    impute_strategy: str = "median"     # SimpleImputer strategy for missing numeric values
    # Off: data_pipeline already supplies temperature_missing, so this would duplicate it.
    add_missing_indicator: bool = False
    use_splines: bool = True            # False = plain scaled features (the original model)
    spline_n_knots: int = 20            # more knots = more flexible curve per feature
    spline_degree: int = 3

    # --- classifier ---
    C: float = 1.0                      # inverse regularisation strength
    class_weight: str | None = "balanced"  # only ~20% of rows need maintenance
    max_iter: int = 2000

    # --- tuning (cross-validation on the training set only) ---
    tune: bool = True
    param_grid: dict = field(default_factory=lambda: {
        "clf__C": [0.1, 1.0, 10.0],
        "preprocess__num__splines__n_knots": [10, 20],
    })
    tune_scoring: str = "average_precision"  # = PR AUC: ranking quality on the rare class
    threshold_metric: str | None = "mcc"    # key of utils.THRESHOLD_SCORERS; None keeps the 0.5 cut-off
    cv_folds: int = 5
    n_jobs: int = -1
    random_state: int = cfg.RANDOM_STATE

    # --- output ---
    save_model_path: str | None = field(default_factory=lambda: u.model_path("Logistic regression"))  # None = do not save


def build_preprocessor(config: LogRegConfig) -> ColumnTransformer:
    """Impute, (spline-)transform and scale numeric columns; one-hot encode categorical columns."""
    numeric_steps = [
        ("impute", SimpleImputer(strategy=config.impute_strategy, add_indicator=config.add_missing_indicator)),
    ]
    if config.use_splines:
        # extrapolation="constant": values outside the training range get the edge value,
        # instead of the curve shooting off to +/- infinity.
        numeric_steps.append(("splines", SplineTransformer(
            n_knots=config.spline_n_knots,
            degree=config.spline_degree,
            extrapolation="constant",
        )))
    else:
        numeric_steps.append(("scale", StandardScaler()))

    transformers = [("num", Pipeline(numeric_steps), config.numeric_features)]
    if config.categorical_features:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore"), config.categorical_features)
        )
    return ColumnTransformer(transformers)


def build_logreg_model(config: LogRegConfig | None = None) -> Pipeline:
    """Preprocessing followed by a logistic regression, as one sklearn Pipeline."""
    config = config or LogRegConfig()
    clf = LogisticRegression(
        C=config.C,
        class_weight=config.class_weight,
        max_iter=config.max_iter,
        random_state=config.random_state,
    )
    return Pipeline([("preprocess", build_preprocessor(config)), ("clf", clf)])


def _param_grid_for(config: LogRegConfig) -> dict:
    """Drop grid entries for steps the config switched off (e.g. spline knots without splines)."""
    if config.use_splines:
        return config.param_grid
    return {k: v for k, v in config.param_grid.items() if "__splines__" not in k}


def fit_model(config: LogRegConfig, X_train: pd.DataFrame, y_train: pd.Series) -> BaseEstimator:
    """Fit the pipeline. With config.tune, search hyperparameters, then tune the decision threshold."""
    return u.tune_and_fit(
        build_logreg_model(config), X_train, y_train,
        param_grid=_param_grid_for(config) if config.tune else None,
        tune_scoring=config.tune_scoring,
        threshold_metric=config.threshold_metric,
        cv_folds=config.cv_folds,
        n_jobs=config.n_jobs,
        random_state=config.random_state,
    )


def run_train(config: LogRegConfig | None = None) -> BaseEstimator:
    """Load the data, fit the model and print its test-set evaluation."""
    config = config or LogRegConfig()
    # Missing values are still NaN here; the pipeline imputes them after the split.
    X_train, X_test, y_train, y_test = data_pipeline.load_train_test()

    model = fit_model(config, X_train, y_train)

    evaluate.evaluate(model, X_test, y_test, name="Logistic regression")

    if config.save_model_path:
        u.save_model(model, config.save_model_path)
    return model


def parse_args(argv: list[str] | None = None) -> LogRegConfig:
    """Build a LogRegConfig from command-line options (unset options keep their defaults)."""
    defaults = LogRegConfig()
    p = argparse.ArgumentParser(description="Train the logistic regression maintenance model.")
    p.add_argument("--no-tune", action="store_true", help="skip the hyperparameter grid search")
    p.add_argument("--no-splines", action="store_true", help="use plain scaled features (original model)")
    p.add_argument("--n-knots", type=int, default=defaults.spline_n_knots, help="spline knots per feature")
    p.add_argument("--C", type=float, default=defaults.C, help="inverse regularisation strength")
    p.add_argument("--threshold-metric", default=defaults.threshold_metric,
                   choices=[*u.THRESHOLD_SCORERS, "none"],
                   help="metric used to tune the decision threshold; 'none' keeps 0.5")
    p.add_argument("--use-machine-id", action="store_true", help="one-hot encode machine_id as a feature")
    p.add_argument("--cv-folds", type=int, default=defaults.cv_folds)
    p.add_argument("--save-model", default=defaults.save_model_path, metavar="PATH",
                   help=f"where to save the fitted model (default: {defaults.save_model_path})")
    p.add_argument("--no-save", action="store_true", help="do not save the fitted model")
    a = p.parse_args(argv)

    return LogRegConfig(
        tune=not a.no_tune,
        use_splines=not a.no_splines,
        spline_n_knots=a.n_knots,
        C=a.C,
        threshold_metric=None if str(a.threshold_metric).lower() == "none" else a.threshold_metric,
        categorical_features=list(cfg.LIST_CATEGORICAL_FEATURES) if a.use_machine_id else [],
        cv_folds=a.cv_folds,
        save_model_path=None if a.no_save else a.save_model,
    )


if __name__ == "__main__":
    model = run_train(parse_args())
