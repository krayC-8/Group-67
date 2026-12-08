"""
Training pipeline for predicting maintenance_required.

Model: random forest.

The decision threshold is tuned by cross-validated MCC on the training set (as for the other
two models), instead of the default 0.5: the EDA recommends tuning it, and class_weight="balanced"
pushes many normal readings just above 0.5, which caused a large number of false alarms.

Usage (from the repository root):
    python src/train_randomforest.py              # train, evaluate and save the model
    python src/train_randomforest.py --no-save    # do not overwrite the saved model

The fitted model is saved to saved_model/random_forest.joblib (see config.MODEL_FILES),
so `python src/evaluate.py` can compare it with the other models without retraining.
"""

import argparse

from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

import config as cfg
import data_pipeline
import evaluate
import utils as u


def build_randomforest_model(use_machine_id:bool=False) -> Pipeline:
    """Median-impute numeric columns, optionally one-hot encode machine_id, then fit a random forest."""
    # Trees split on thresholds, so numeric columns do not need scaling.
    # Imputing here (not in data_pipeline) means the median is learnt from the training rows only.
    # machine_id carries no signal (EDA section 12), so it is dropped unless asked for; the "cat"
    # step stays in the pipeline so randomforest_report.py can switch it on for comparison.
    # The forest settings are the RF_ values in config.py.
    preprocess = ColumnTransformer([
        ("num", SimpleImputer(strategy=cfg.RF_IMPUTE_STRATEGY), cfg.LIST_NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore") if use_machine_id else "drop",
         cfg.LIST_CATEGORICAL_FEATURES),
    ])
    clf = RandomForestClassifier(
        n_estimators=cfg.RF_N_ESTIMATORS,
        min_samples_leaf=cfg.RF_MIN_SAMPLES_LEAF,
        class_weight=cfg.RF_CLASS_WEIGHT,
        n_jobs=cfg.RF_N_JOBS,
        random_state=cfg.RANDOM_STATE,
    )
    return Pipeline([("preprocess", preprocess), ("clf", clf)])


def fit_model(X_train, y_train, use_machine_id:bool=False,
              threshold_metric:str|None=cfg.RF_THRESHOLD_METRIC) -> BaseEstimator:
    """Fit the forest, then tune the decision threshold for `threshold_metric` with CV on the
    training set (a key of utils.THRESHOLD_SCORERS; None keeps cfg.DEFAULT_THRESHOLD)."""
    return u.tune_and_fit(
        build_randomforest_model(use_machine_id), X_train, y_train,
        param_grid=None,                  # fixed forest settings, no grid search
        threshold_metric=threshold_metric,
        cv_folds=cfg.RF_CV_FOLDS,
        n_jobs=cfg.RF_CV_N_JOBS,
    )


def run_train(save_model_path:str|None=u.model_path("Random forest"), use_machine_id:bool=False,
              threshold_metric:str|None=cfg.RF_THRESHOLD_METRIC) -> BaseEstimator:
    """Load the data, fit the model, print its test-set evaluation and save it (None = don't save)."""
    # Missing values are still NaN here; the pipeline imputes them after the split.
    X_train, X_test, y_train, y_test = data_pipeline.load_train_test()

    model = fit_model(X_train, y_train, use_machine_id, threshold_metric)

    evaluate.evaluate(model, X_test, y_test, name="Random forest")

    if save_model_path:
        u.save_model(model, save_model_path)
    return model


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train the random forest maintenance model.")
    p.add_argument("--no-save", action="store_true", help="do not save the fitted model")
    p.add_argument("--use-machine-id", action="store_true", help="one-hot encode machine_id as a feature")
    p.add_argument("--threshold-metric", default=cfg.RF_THRESHOLD_METRIC, choices=[*u.THRESHOLD_SCORERS, "none"],
                   help=f"metric used to tune the decision threshold; 'none' keeps {cfg.DEFAULT_THRESHOLD}")
    args = p.parse_args()
    model = run_train(save_model_path=None if args.no_save else u.model_path("Random forest"),
                      use_machine_id=args.use_machine_id,
                      threshold_metric=None if args.threshold_metric == "none" else args.threshold_metric)
