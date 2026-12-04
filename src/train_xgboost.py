"""
Training pipeline for predicting maintenance_required.

Model: XGBoost (gradient boosted trees).
"""

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

import data_pipeline
import evaluate
import utils as u


def build_xgboost_model(scale_pos_weight:float) -> Pipeline:
    """One-hot encode categorical columns, pass numeric columns through, then fit XGBoost."""
    # Trees split on thresholds, so numeric columns do not need scaling.
    # Dense one-hot output on purpose: XGBoost reads the absent cells of a sparse matrix
    # as "missing" rather than 0, which would also hit genuine 0.0 sensor readings.
    preprocess = ColumnTransformer([
        ("num", "passthrough", data_pipeline.LIST_NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), data_pipeline.LIST_CATEGORICAL_FEATURES),
    ])
    clf = XGBClassifier(
        n_estimators=300,
        learning_rate=0.1,
        max_depth=6,
        scale_pos_weight=scale_pos_weight,  # XGBoost's version of class_weight="balanced"
        eval_metric="logloss",
        n_jobs=-1,
        random_state=u.RANDOM_STATE,
    )
    return Pipeline([("preprocess", preprocess), ("clf", clf)])


def run_train() -> Pipeline:
    X_train, X_test, y_train, y_test = data_pipeline.load_train_test()

    # Ratio of negatives to positives (~4 here) so missed maintenance cases cost more.
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    model = build_xgboost_model(scale_pos_weight)
    model.fit(X_train, y_train)

    evaluate.evaluate(model, X_test, y_test, name="XGBoost")
    return model


if __name__ == "__main__":
    model = run_train()
