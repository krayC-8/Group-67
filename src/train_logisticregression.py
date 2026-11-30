"""
This is the end-to-end ML pipeline.
The objective of this is to predict if a machine is due for maintenance to prevent failures at critcal junctures during production runs.
Help build an alert system that can identfy when a machine is due for maintenance, minimizing any unscheduled machine downtime.

"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

import utils as u
from clean import run_clean, run_feature_label_split

RANDOM_STATE:int = 67
TEST_SIZE:float = 0.2

# Columns used by the model. Anything not listed here (e.g. timestamp) is dropped.
LIST_NUMERIC_FEATURES = [
    "temperature",
    "vibration",
    "humidity",
    "pressure",
    "energy_consumption",
]
LIST_CATEGORICAL_FEATURES = [
    "machine_id",
]


def build_logreg_model() -> Pipeline:
    """Scale numeric columns, one-hot encode categorical columns, then fit a logistic regression."""
    preprocess = ColumnTransformer([
        ("num", StandardScaler(), LIST_NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), LIST_CATEGORICAL_FEATURES),
    ])
    # class_weight="balanced": only ~20% of rows need maintenance, so without this
    # the model is biased towards predicting "no maintenance" and misses alerts.
    clf = LogisticRegression(class_weight="balanced", max_iter=1000)
    return Pipeline([("preprocess", preprocess), ("clf", clf)])


def evaluate(model:Pipeline, X:pd.DataFrame, y:pd.Series) -> None:
    """Print classification metrics for a fitted model on the given data."""
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    print("Confusion matrix (rows = actual, cols = predicted):")
    print(confusion_matrix(y, pred))
    print(classification_report(y, pred, digits=3))
    print(f"ROC AUC: {roc_auc_score(y, proba):.3f}")


def run_train() -> Pipeline:
    d = run_clean()
    features, labels = run_feature_label_split(d)
    X = features[LIST_NUMERIC_FEATURES + LIST_CATEGORICAL_FEATURES]
    y = labels["maintenance_required"]

    # stratify keeps the same maintenance/no-maintenance ratio in train and test.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    model = build_logreg_model()
    model.fit(X_train, y_train)

    print("=== Logistic regression: test set ===")
    evaluate(model, X_test, y_test)
    return model


if __name__ == "__main__":
    model = run_train()
