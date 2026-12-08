"""
Training pipeline for predicting maintenance_required.

Model: XGBoost (gradient boosted trees).

Why the model is built this way (findings from the EDA):
- The label is driven by single-feature thresholds (temperature > 90 or |vibration| > 80
  always means maintenance) with no interactions between features. Shallow trees
  (depth 1-3) capture exactly that; the previous depth-6 trees add nothing
  (CV PR AUC 0.610 at depth 6 vs 0.613 at depth 3, see src/xgboost_report.py).
- XGBoost handles missing values itself: at every split it learns which branch missing
  temperatures should go down. So temperatures are NOT imputed (no leakage, and the
  "missing may hide a high reading" signal is kept).
- machine_id carries no signal, so it is left out by default.
- Hyperparameters are chosen by cross-validated PR AUC, and the decision threshold by
  cross-validated MCC, both on the training set only; the test set is used once.
- The label fires on strongly negative AND strongly positive vibration. data_pipeline.run_clean
  supplies vibration_magnitude (= |vibration|) for every model, so the rule is a single split.
- data_pipeline also adds the EDA's threshold flags and temperature_missing. Trees can learn
  the thresholds themselves, so the flags change little here; they matter most for the
  linear model, but every model uses the same feature set so the results compare fairly.
- Derived columns (data_pipeline.LEAKY_COLUMNS: machine_status, anomaly_flag,
  predicted_remaining_life, failure_type, downtime_risk) are blocked: they are outputs of the
  same process as the label, so they leak it (e.g. anomaly_flag == 1 always means maintenance)
  and would not exist at prediction time.
- After evaluation the script reports which features matter (gain importance and permutation
  importance on the test set), as the problem statement requires.

Usage (from the repository root):
    python src/train_xgboost.py                          # tuned model (default)
    python src/train_xgboost.py --no-tune                # single fit with the defaults
    python src/train_xgboost.py --threshold-metric f1
    python src/train_xgboost.py --save-model saved_model/xgb_experiment.joblib
    python src/train_xgboost.py --no-save                # do not overwrite the saved model
    python src/train_xgboost.py --help

The fitted model is saved to saved_model/xgboost.joblib by default (see config.MODEL_FILES),
so `python src/evaluate.py` can compare it with the other models without retraining.
"""

import argparse
import copy
from dataclasses import dataclass, field

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

import config as cfg
import data_pipeline
import evaluate
import utils as u


@dataclass
class XGBConfig:
    """All settings for the XGBoost pipeline, in one place.

    The defaults come from the XGB_ settings in config.py (documented there); edit them
    there. Pass values here only to change a single run (the command-line options do this).
    """

    # --- features ---
    numeric_features: list[str] = field(default_factory=lambda: list(cfg.LIST_NUMERIC_FEATURES))
    # Empty by default: machine_id has no predictive signal.
    categorical_features: list[str] = field(default_factory=list)

    # --- classifier ---
    n_estimators: int = cfg.XGB_N_ESTIMATORS
    max_depth: int = cfg.XGB_MAX_DEPTH
    learning_rate: float = cfg.XGB_LEARNING_RATE
    min_child_weight: float = cfg.XGB_MIN_CHILD_WEIGHT
    subsample: float = cfg.XGB_SUBSAMPLE
    colsample_bytree: float = cfg.XGB_COLSAMPLE_BYTREE
    reg_lambda: float = cfg.XGB_REG_LAMBDA
    balance_classes: bool = cfg.XGB_BALANCE_CLASSES
    eval_metric: str = cfg.XGB_EVAL_METRIC
    xgb_n_jobs: int = cfg.XGB_THREADS

    # --- tuning (cross-validation on the training set only) ---
    tune: bool = cfg.XGB_TUNE
    param_grid: dict = field(default_factory=lambda: copy.deepcopy(cfg.XGB_PARAM_GRID))
    tune_scoring: str = cfg.XGB_TUNE_SCORING
    threshold_metric: str | None = cfg.XGB_THRESHOLD_METRIC
    cv_folds: int = cfg.XGB_CV_FOLDS
    n_jobs: int = cfg.XGB_N_JOBS
    random_state: int = cfg.RANDOM_STATE

    # --- reporting / output ---
    importance_repeats: int = cfg.XGB_IMPORTANCE_REPEATS
    save_model_path: str | None = field(default_factory=lambda: u.model_path("XGBoost"))  # None = do not save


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
        eval_metric=config.eval_metric,
        n_jobs=config.xgb_n_jobs,
        random_state=config.random_state,
    )
    return Pipeline([("preprocess", build_preprocessor(config)), ("clf", clf)])


def fit_model(config: XGBConfig, X_train: pd.DataFrame, y_train: pd.Series) -> BaseEstimator:
    """Fit the pipeline. With config.tune, search hyperparameters, then tune the decision threshold."""
    data_pipeline.check_no_leakage([*config.numeric_features, *config.categorical_features])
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


def report_gain_importance(model: BaseEstimator) -> pd.Series:
    """Print the share of total gain (loss reduction) per model input column: what the model *uses*."""
    pipe = u.find_pipeline(model)
    names = [n.split("__", 1)[1] for n in pipe.named_steps["preprocess"].get_feature_names_out()]
    gain = pd.Series(pipe.named_steps["clf"].get_booster().get_score(importance_type="gain"))
    gain.index = [names[int(k[1:])] for k in gain.index]          # booster names are f0, f1, ...
    gain = gain.reindex(names).fillna(0.0)
    gain = gain / gain.sum()

    print("\nFeature importance (gain, per model input column):")
    print(gain.sort_values(ascending=False).round(4).to_string())
    return gain


def report_feature_importance(model: BaseEstimator, X_test: pd.DataFrame, y_test: pd.Series,
                              config: XGBConfig) -> pd.DataFrame:
    """Print two views of which features drive the prediction.

    - gain: average loss reduction when the model splits on the feature (what the model *uses*).
    - permutation: drop in test PR AUC when the feature is shuffled (what the model *needs*),
      computed on the original input columns.
    """
    report_gain_importance(model)
    return evaluate.report_permutation_importance(
        model, X_test, y_test, scoring=config.tune_scoring,
        n_repeats=config.importance_repeats, random_state=config.random_state,
    )


def run_train(config: XGBConfig | None = None) -> BaseEstimator:
    """Load the data, fit the model, print its test-set evaluation and feature importance."""
    config = config or XGBConfig()
    # Missing temperatures stay NaN: XGBoost handles missing values natively.
    X_train, X_test, y_train, y_test = data_pipeline.load_train_test()

    model = fit_model(config, X_train, y_train)

    evaluate.evaluate(model, X_test, y_test, name="XGBoost")
    report_feature_importance(model, X_test, y_test, config)

    if config.save_model_path:
        u.save_model(model, config.save_model_path)
    return model


def parse_args(argv: list[str] | None = None) -> XGBConfig:
    """Build an XGBConfig from command-line options (unset options keep their defaults).

    Note: with tuning on (the default) the grid in cfg.XGB_PARAM_GRID overrides --max-depth,
    --learning-rate and --n-estimators; those flags only take effect together with --no-tune.
    """
    defaults = XGBConfig()
    p = argparse.ArgumentParser(description="Train the XGBoost maintenance model.")
    p.add_argument("--no-tune", action="store_true", help="skip the hyperparameter grid search")
    p.add_argument("--max-depth", type=int, default=defaults.max_depth)
    p.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    p.add_argument("--n-estimators", type=int, default=defaults.n_estimators)
    p.add_argument("--threshold-metric", default=defaults.threshold_metric,
                   choices=[*u.THRESHOLD_SCORERS, "none"],
                   help=f"metric used to tune the decision threshold; 'none' keeps {cfg.DEFAULT_THRESHOLD}")
    p.add_argument("--use-machine-id", action="store_true", help="one-hot encode machine_id as a feature")
    p.add_argument("--cv-folds", type=int, default=defaults.cv_folds)
    p.add_argument("--save-model", default=defaults.save_model_path, metavar="PATH",
                   help=f"where to save the fitted model (default: {defaults.save_model_path})")
    p.add_argument("--no-save", action="store_true", help="do not save the fitted model")
    a = p.parse_args(argv)

    return XGBConfig(
        tune=not a.no_tune,
        max_depth=a.max_depth,
        learning_rate=a.learning_rate,
        n_estimators=a.n_estimators,
        threshold_metric=None if a.threshold_metric == "none" else a.threshold_metric,
        categorical_features=list(cfg.LIST_CATEGORICAL_FEATURES) if a.use_machine_id else [],
        cv_folds=a.cv_folds,
        save_model_path=None if a.no_save else a.save_model,
    )


if __name__ == "__main__":
    model = run_train(parse_args())
