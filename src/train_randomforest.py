"""
Training pipeline for predicting maintenance_required.

Model: random forest.

Tuned in the same two stages as the other two models (utils.tune_and_fit), on the training
set only:
1. hyperparameters: a grid over the leaf size and whether to use machine_id
   (config.RANDOM_FOREST["param_grid"]), chosen by cross-validated PR AUC;
2. decision threshold: chosen by cross-validated MCC, instead of the default 0.5. The EDA
   recommends tuning it, and class_weight="balanced" pushes many normal readings just above
   0.5, which caused a large number of false alarms.

All default settings, including the grid, are in config.RANDOM_FOREST and the shared tuning
section of config.py; the options below override them per run.

Usage (from the repository root):
    python src/train_randomforest.py              # tune, train, evaluate and save the model
    python src/train_randomforest.py --no-tune    # skip the grid: leaf size 50, no machine_id
    python src/train_randomforest.py --no-save    # do not overwrite the saved model
    python src/train_randomforest.py --help

The fitted model is saved to saved_model/random_forest.joblib (see config.MODEL_FILES),
so `python src/evaluate.py` can compare it with the other models without retraining.
"""

import argparse
from dataclasses import dataclass, field

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

import config as cfg
import utils as u

NAME = "Random forest"                # display name, key of config.MODEL_FILES
DEFAULTS = cfg.RANDOM_FOREST


@dataclass
class RFConfig(u.TrainConfig):
    """All settings for the random forest pipeline. Defaults: config.RANDOM_FOREST.

    Inherits the features, tuning and output settings shared by every model (utils.TrainConfig).
    machine_id is switched on and off with `use_machine_id` (the grid searches both), not
    through `categorical_features`.
    """

    # --- forest (used as is with --no-tune; the grid overrides the leaf size and machine_id) ---
    n_estimators: int = DEFAULTS["n_estimators"]
    min_samples_leaf: int = DEFAULTS["min_samples_leaf"]
    class_weight: str | None = DEFAULTS["class_weight"]
    use_machine_id: bool = DEFAULTS["use_machine_id"]

    # --- tuning and output (overriding utils.TrainConfig) ---
    param_grid: dict = field(default_factory=lambda: u.copy_grid(DEFAULTS["param_grid"]))
    n_jobs: int = DEFAULTS["n_jobs"]
    save_model_path: str | None = field(default_factory=lambda: u.model_path(NAME))


def machine_id_step(use_machine_id: bool):
    """The preprocessing step for machine_id: one-hot encoded, or "drop" to leave it out."""
    return OneHotEncoder(handle_unknown="ignore") if use_machine_id else "drop"


def sklearn_param_grid(config: RFConfig) -> dict:
    """config.param_grid in sklearn's step__parameter names.

    config.py keeps plain values, so the machine_id choice is stored as "use_machine_id":
    [False, True]; here it becomes the "cat" step's options ("drop" or a OneHotEncoder).
    """
    grid = {}
    for key, values in config.param_grid.items():
        if key == "use_machine_id":
            grid["preprocess__cat"] = [machine_id_step(v) for v in values]
        else:
            grid[key] = list(values)
    return grid


def build_randomforest_model(config: RFConfig | None = None) -> Pipeline:
    """Median-impute numeric columns, optionally one-hot encode machine_id, then fit a random forest."""
    config = config or RFConfig()
    # Trees split on thresholds, so numeric columns do not need scaling.
    # Imputing here (not in data_pipeline) means the median is learnt from the training rows only.
    # Median, as the EDA recommends: as accurate as the mean (MAE 8.09) and robust to outliers.
    # The "cat" step is always present, so the grid can switch machine_id on and off.
    preprocess = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), config.numeric_features),
        ("cat", machine_id_step(config.use_machine_id), cfg.LIST_CATEGORICAL_FEATURES),
    ])
    clf = RandomForestClassifier(
        n_estimators=config.n_estimators,
        min_samples_leaf=config.min_samples_leaf,   # stops trees memorising single rows
        class_weight=config.class_weight,           # only ~20% of rows need maintenance
        n_jobs=-1,                                  # each forest uses every core
        random_state=config.random_state,
    )
    return Pipeline([("preprocess", preprocess), ("clf", clf)])


def fit_model(config: RFConfig, X_train: pd.DataFrame, y_train: pd.Series) -> BaseEstimator:
    """Fit the forest: with config.tune, grid-search the hyperparameters first; then tune the
    decision threshold. Both stages use cross-validation on the training set only."""
    return u.tune_and_fit(build_randomforest_model(config), X_train, y_train,
                          **config.tuning_kwargs(sklearn_param_grid(config)))


def run_train(config: RFConfig | None = None) -> BaseEstimator:
    """Load the data, fit the model, print its test-set evaluation and save it.

    Missing temperatures are still NaN in the data; the pipeline imputes them after the split.
    """
    config = config or RFConfig()
    return u.train_evaluate_save(NAME, config, fit_model)


def parse_args(argv: list[str] | None = None) -> RFConfig:
    """Build an RFConfig from command-line options (unset options keep their defaults).

    Note: with tuning on (the default) the grid overrides --min-samples-leaf and
    --use-machine-id; those flags only take effect together with --no-tune.
    """
    defaults = RFConfig()
    p = argparse.ArgumentParser(description="Train the random forest maintenance model.")
    u.add_common_args(p, defaults)
    p.add_argument("--min-samples-leaf", type=int, default=defaults.min_samples_leaf,
                   help="minimum rows per leaf (only with --no-tune)")
    a = p.parse_args(argv)

    return RFConfig(
        **u.common_config_args(a),
        min_samples_leaf=a.min_samples_leaf,
        use_machine_id=a.use_machine_id,
    )


if __name__ == "__main__":
    model = run_train(parse_args())
