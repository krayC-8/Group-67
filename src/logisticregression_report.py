"""
Generate the figures and numbers behind docs/LogisticRegression/LogisticRegression_Presentation.md.

The model is trained exactly as in train_logisticregression.py (same split, grid, threshold
tuning), but the grid-search results, curves and error analysis are also saved for the report.

Outputs:
    docs/LogisticRegression/logisticregression_figures/*.png    figures
    docs/LogisticRegression/logisticregression_metrics.json     every number quoted in the presentation

Usage (from the repository root):
    python src/logisticregression_report.py
"""

import os
from dataclasses import replace

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config as cfg
import data_pipeline
import evaluate
import report_plots as rp
import train_logisticregression as tl
import utils as u
from evaluate import scores_at

FIG_DIR = cfg.LOGREG_FIGURE_DIR
NAME = "Logistic regression"


def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    sns.set_theme(style="whitegrid")
    metrics: dict = {}

    pipe = data_pipeline.DataPipeline()   # one load + clean, shared by every section below
    X_train, X_test, y_train, y_test = pipe.split
    config = tl.LogRegConfig()
    cv = u.make_cv(config.cv_folds)   # the same time-ordered folds as the training script
    metrics["data"] = rp.data_summary(X_train, X_test, y_test, config.numeric_features)

    # ---------------------------------------------------------------- 1. hyperparameter grid
    print("Grid search ...")
    search = GridSearchCV(
        tl.build_logreg_model(config), config.param_grid,
        scoring=config.tune_scoring, cv=cv, n_jobs=config.n_jobs,
    ).fit(X_train, y_train)
    grid = pd.DataFrame(search.cv_results_)[[
        "param_clf__C", "param_preprocess__num__splines__n_knots", "mean_test_score", "std_test_score",
    ]]
    grid.columns = ["C", "n_knots", "cv_pr_auc", "cv_std"]
    grid = grid.sort_values("cv_pr_auc", ascending=False)

    # Reference: the original model, a straight line per feature (no splines)
    plain_cv = cross_val_score(
        tl.build_logreg_model(replace(config, use_splines=False)), X_train, y_train,
        scoring=config.tune_scoring, cv=cv, n_jobs=config.n_jobs,
    )
    best = search.best_params_
    metrics["grid"] = grid.to_dict(orient="records")
    metrics["best_params"] = {"C": best["clf__C"], "spline_n_knots": best["preprocess__num__splines__n_knots"]}
    metrics["best_cv_pr_auc"] = float(search.best_score_)
    metrics["no_splines_cv_pr_auc"] = float(plain_cv.mean())

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=grid.assign(knots=grid.n_knots.astype(str) + " knots"),
                x="C", y="cv_pr_auc", hue="knots", ax=ax)
    ax.axhline(plain_cv.mean(), color="red", linestyle="--",
               label=f"No splines (straight lines) reference ({plain_cv.mean():.3f})")
    low = min(grid.cv_pr_auc.min(), plain_cv.mean())
    ax.set_ylim(low - 0.02, grid.cv_pr_auc.max() + 0.01)
    ax.set_title(f"Cross-validated PR-AUC by Hyperparameter Setting (training set, {cv.n_splits} time-ordered folds)")
    ax.set_xlabel("C (inverse regularisation strength)")
    ax.set_ylabel("CV PR-AUC")
    ax.legend(fontsize=8, loc="lower right")
    rp.save(fig, FIG_DIR, "01_hyperparameter_grid_cv_pr_auc")

    # ---------------------------------------------------------------- 2. final model
    print("Final model (best params + threshold tuning) ...")
    final_config = replace(config, tune=False, **metrics["best_params"])
    model = tl.fit_model(final_config, X_train, y_train)
    threshold = float(model.best_threshold_)
    proba = model.predict_proba(X_test)[:, 1]
    pred = model.predict(X_test)

    test = evaluate.evaluate(model, X_test, y_test, name=NAME)
    metrics["test"] = {k: float(v) for k, v in test.items() if k != "model"}
    # Report only (not a headline metric): quoted in the presentation to show why accuracy misleads.
    metrics["test"]["accuracy"] = float(accuracy_score(y_test, pred))
    metrics["threshold_cv_mcc"] = float(model.best_score_)
    metrics["at_tuned_threshold"] = scores_at(y_test, proba, threshold)
    metrics["at_default_threshold"] = scores_at(y_test, proba, cfg.DEFAULT_THRESHOLD)

    metrics["confusion_matrix"] = rp.plot_confusion_matrix(y_test, pred, threshold, FIG_DIR)
    rp.plot_pr_curve(y_test, proba, threshold, metrics["test"]["pr_auc"], NAME, FIG_DIR)
    rp.plot_roc_curve(y_test, proba, metrics["test"]["roc_auc"], NAME, FIG_DIR)
    rp.plot_threshold_tradeoff(y_test, proba, FIG_DIR, [(threshold, "Tuned (CV MCC)")])
    rp.plot_probability_distribution(y_test, proba, threshold, FIG_DIR)

    # ---------------------------------------------------------------- 3. feature importance
    # Spline coefficients are not readable one by one (20+ per feature), so importance is
    # measured by permutation, and the shape of each effect by partial dependence.
    perm = evaluate.report_permutation_importance(
        model, X_test, y_test, scoring=config.tune_scoring, random_state=config.random_state,
    )
    metrics["permutation_importance"] = perm["perm_mean"].to_dict()

    fig, ax = plt.subplots(figsize=(8, 5))
    rp.plot_permutation_importance(perm, ax)
    rp.save(fig, FIG_DIR, "07_feature_importance")

    effects = rp.plot_feature_effects(model, X_train, config.numeric_features, FIG_DIR)
    metrics["feature_effect_range"] = {
        col: {"min_avg_proba": min(e["avg_proba"]), "max_avg_proba": max(e["avg_proba"])}
        for col, e in effects.items()
    }

    # ---------------------------------------------------------------- 4. error analysis
    metrics.update(rp.recall_by_case(pipe.test_rows(), y_test, pred, FIG_DIR))

    # ---------------------------------------------------------------- 5. why the leakage guard exists
    leaky = rp.leaky_frame(pipe.cleaned, config.numeric_features)
    leak_model = Pipeline([
        ("preprocess", ColumnTransformer([
            ("num", Pipeline([("impute", SimpleImputer(strategy=config.impute_strategy)),
                              ("scale", StandardScaler())]), config.numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["machine_status", "failure_type"]),
        ], remainder=StandardScaler())),
        ("clf", LogisticRegression(class_weight=config.class_weight, max_iter=config.max_iter,
                                   random_state=config.random_state)),
    ])
    leak_model.fit(leaky.loc[X_train.index], y_train)
    leak_proba = leak_model.predict_proba(leaky.loc[X_test.index])[:, 1]
    metrics["leaky_model"] = {
        "pr_auc": average_precision_score(y_test, leak_proba),
        "roc_auc": roc_auc_score(y_test, leak_proba),
        **scores_at(y_test, leak_proba, cfg.DEFAULT_THRESHOLD),
    }

    rp.write_metrics(metrics, cfg.LOGREG_METRICS_FILE)


if __name__ == "__main__":
    main()
