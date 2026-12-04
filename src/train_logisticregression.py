"""
This is the end-to-end ML pipeline.
The objective of this is to predict if a machine is due for maintenance to prevent failures at critcal junctures during production runs.
Help build an alert system that can identfy when a machine is due for maintenance, minimizing any unscheduled machine downtime.

Model: logistic regression.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

import data_pipeline
import evaluate as u


def build_logreg_model() -> Pipeline:
    """Scale numeric columns, one-hot encode categorical columns, then fit a logistic regression."""
    preprocess = ColumnTransformer([
        ("num", StandardScaler(), data_pipeline.LIST_NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), data_pipeline.LIST_CATEGORICAL_FEATURES),
    ])
    # class_weight="balanced": only ~20% of rows need maintenance, so without this
    # the model is biased towards predicting "no maintenance" and misses alerts.
    clf = LogisticRegression(class_weight="balanced", max_iter=1000)
    return Pipeline([("preprocess", preprocess), ("clf", clf)])


def run_train() -> Pipeline:
    X_train, X_test, y_train, y_test = data_pipeline.load_train_test()

    model = build_logreg_model()
    model.fit(X_train, y_train)

    u.evaluate(model, X_test, y_test, name="Logistic regression")
    return model


if __name__ == "__main__":
    model = run_train()
