"""
Training pipeline for predicting maintenance_required.

Model: random forest.

Usage (from the repository root):
    python src/train_randomforest.py              # train, evaluate and save the model
    python src/train_randomforest.py --no-save    # do not overwrite the saved model

The fitted model is saved to saved_model/random_forest.joblib (see config.MODEL_FILES),
so `python src/evaluate.py` can compare it with the other models without retraining.
"""

import argparse

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

import config as cfg
import data_pipeline
import evaluate
import utils as u


def build_randomforest_model() -> Pipeline:
    """Mean-impute numeric columns, one-hot encode categorical columns, then fit a random forest."""
    # Trees split on thresholds, so numeric columns do not need scaling.
    # Imputing here (not in data_pipeline) means the mean is learnt from the training rows only.
    preprocess = ColumnTransformer([
        ("num", SimpleImputer(strategy="mean"), cfg.LIST_NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cfg.LIST_CATEGORICAL_FEATURES),
    ])
    clf = RandomForestClassifier(
        n_estimators=200,
        min_samples_leaf=5,          # stops trees memorising single rows
        class_weight="balanced",     # only ~20% of rows need maintenance
        n_jobs=-1,
        random_state=cfg.RANDOM_STATE,
    )
    return Pipeline([("preprocess", preprocess), ("clf", clf)])


def run_train(save_model_path:str|None=u.model_path("Random forest")) -> Pipeline:
    """Load the data, fit the model, print its test-set evaluation and save it (None = don't save)."""
    # impute=False: missing values are imputed inside the pipeline, after the split.
    X_train, X_test, y_train, y_test = data_pipeline.load_train_test(impute=False)

    model = build_randomforest_model()
    model.fit(X_train, y_train)

    evaluate.evaluate(model, X_test, y_test, name="Random forest")

    if save_model_path:
        u.save_model(model, save_model_path)
    return model


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train the random forest maintenance model.")
    p.add_argument("--no-save", action="store_true", help="do not save the fitted model")
    args = p.parse_args()
    model = run_train(save_model_path=None if args.no_save else u.model_path("Random forest"))
