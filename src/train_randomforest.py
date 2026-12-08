"""
Training pipeline for predicting maintenance_required.

Model: random forest.

Tuned in the same two stages as the other two models (utils.tune_and_fit), on the training
set only:
1. hyperparameters: a grid over the leaf size and whether to use machine_id (PARAM_GRID),
   chosen by cross-validated PR AUC;
2. decision threshold: chosen by cross-validated MCC, instead of the default 0.5. The EDA
   recommends tuning it, and class_weight="balanced" pushes many normal readings just above
   0.5, which caused a large number of false alarms.

Usage (from the repository root):
    python src/train_randomforest.py              # tune, train, evaluate and save the model
    python src/train_randomforest.py --no-tune    # skip the grid: cfg.RF_MIN_SAMPLES_LEAF, no machine_id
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

# Stage 1 grid, scored by cross-validated cfg.RF_TUNE_SCORING (PR AUC).
# - min_samples_leaf: small leaves memorise single rows; large leaves smooth the forest
#   and also keep the saved model small (it reached ~80 MB at leaf size 5).
# - preprocess__cat: "drop" leaves machine_id out (the EDA found no signal in it, p = 0.24);
#   the OneHotEncoder puts it back in, to check that finding on the model.
# randomforest_report.py plots the CV score of every combination.
PARAM_GRID: dict = {
    "clf__min_samples_leaf": cfg.RF_GRID_MIN_SAMPLES_LEAF,
    "preprocess__cat": ["drop", OneHotEncoder(handle_unknown="ignore")],
}


def build_randomforest_model(use_machine_id:bool=False,
                             min_samples_leaf:int=cfg.RF_MIN_SAMPLES_LEAF) -> Pipeline:
    """Median-impute numeric columns, optionally one-hot encode machine_id, then fit a random forest.

    The defaults are the settings used with --no-tune. With tuning, PARAM_GRID overrides both.
    """
    # Trees split on thresholds, so numeric columns do not need scaling.
    # Imputing here (not in data_pipeline) means the median is learnt from the training rows only.
    # The "cat" step is always present, so the grid can switch machine_id on and off.
    # The forest settings are the RF_ values in config.py.
    preprocess = ColumnTransformer([
        ("num", SimpleImputer(strategy=cfg.RF_IMPUTE_STRATEGY), cfg.LIST_NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore") if use_machine_id else "drop",
         cfg.LIST_CATEGORICAL_FEATURES),
    ])
    clf = RandomForestClassifier(
        n_estimators=cfg.RF_N_ESTIMATORS,
        min_samples_leaf=min_samples_leaf,
        class_weight=cfg.RF_CLASS_WEIGHT,
        n_jobs=cfg.RF_N_JOBS,
        random_state=cfg.RANDOM_STATE,
    )
    return Pipeline([("preprocess", preprocess), ("clf", clf)])


def fit_model(X_train, y_train, use_machine_id:bool=False,
              threshold_metric:str|None=cfg.RF_THRESHOLD_METRIC, tune:bool=cfg.RF_TUNE) -> BaseEstimator:
    """Fit the forest: with `tune`, grid-search PARAM_GRID first; then tune the decision
    threshold for `threshold_metric` (a key of utils.THRESHOLD_SCORERS; None keeps
    cfg.DEFAULT_THRESHOLD). Both stages use cross-validation on the training set only."""
    return u.tune_and_fit(
        build_randomforest_model(use_machine_id), X_train, y_train,
        param_grid=PARAM_GRID if tune else None,
        tune_scoring=cfg.RF_TUNE_SCORING,
        threshold_metric=threshold_metric,
        cv_folds=cfg.RF_CV_FOLDS,
        n_jobs=cfg.RF_CV_N_JOBS,
    )


def run_train(save_model_path:str|None=u.model_path("Random forest"), use_machine_id:bool=False,
              threshold_metric:str|None=cfg.RF_THRESHOLD_METRIC, tune:bool=cfg.RF_TUNE) -> BaseEstimator:
    """Load the data, fit the model, print its test-set evaluation and save it (None = don't save)."""
    # Missing values are still NaN here; the pipeline imputes them after the split.
    X_train, X_test, y_train, y_test = data_pipeline.load_train_test()

    model = fit_model(X_train, y_train, use_machine_id, threshold_metric, tune)

    evaluate.evaluate(model, X_test, y_test, name="Random forest")

    if save_model_path:
        u.save_model(model, save_model_path)
    return model


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train the random forest maintenance model.")
    p.add_argument("--no-tune", action="store_true",
                   help=f"skip the hyperparameter grid search (leaf size {cfg.RF_MIN_SAMPLES_LEAF})")
    p.add_argument("--no-save", action="store_true", help="do not save the fitted model")
    p.add_argument("--use-machine-id", action="store_true",
                   help="one-hot encode machine_id as a feature (only with --no-tune; the grid decides otherwise)")
    p.add_argument("--threshold-metric", default=cfg.RF_THRESHOLD_METRIC, choices=[*u.THRESHOLD_SCORERS, "none"],
                   help=f"metric used to tune the decision threshold; 'none' keeps {cfg.DEFAULT_THRESHOLD}")
    args = p.parse_args()
    model = run_train(save_model_path=None if args.no_save else u.model_path("Random forest"),
                      use_machine_id=args.use_machine_id,
                      threshold_metric=None if args.threshold_metric == "none" else args.threshold_metric,
                      tune=cfg.RF_TUNE and not args.no_tune)
