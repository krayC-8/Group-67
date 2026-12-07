"""
Training pipeline for predicting maintenance_required.

Model: random forest.
"""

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


def run_train() -> Pipeline:
    # impute=False: missing values are imputed inside the pipeline, after the split.
    X_train, X_test, y_train, y_test = data_pipeline.load_train_test(impute=False)

    model = build_randomforest_model()
    model.fit(X_train, y_train)

    evaluate.evaluate(model, X_test, y_test, name="Random forest")
    return model


if __name__ == "__main__":
    model = run_train()
