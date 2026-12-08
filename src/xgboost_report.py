"""
Generate the figures and numbers behind docs/XGBoost/XGBoost_Presentation.md.

The model is trained exactly as in train_xgboost.py (same split, grid, threshold tuning),
but the grid-search results, curves and error analysis are also saved for the report.

Outputs:
    docs/XGBoost/xgboost_figures/*.png    figures (cfg.XGB_FIGURE_DIR)
    docs/XGBoost/xgboost_metrics.json     every number quoted in the presentation (cfg.XGB_METRICS_FILE)

Usage (from the repository root):
    python src/xgboost_report.py
"""

from dataclasses import replace

import matplotlib
matplotlib.use("Agg")  # write files only, no windows
import pandas as pd
from sklearn.model_selection import GridSearchCV, cross_val_score
from xgboost import XGBClassifier

import config as cfg
import data_pipeline
import evaluate
import report_plots as rp
import train_xgboost as tx
import utils as u

FIG_DIR = cfg.XGB_FIGURE_DIR
NAME = "XGBoost"


def main() -> None:
    """Run every section of the XGBoost report and write its figures and metrics."""
    rp.start_report(FIG_DIR)
    metrics: dict = {}

    pipe = data_pipeline.DataPipeline()   # one load + clean, shared by every section below
    X_train, X_test, y_train, y_test = pipe.split
    config = tx.XGBConfig()
    spw = (y_train == 0).sum() / (y_train == 1).sum()
    cv = u.make_cv(config.cv_folds)   # the same time-ordered folds as the training script
    metrics["data"] = rp.data_summary(X_train, X_test, y_test, config.numeric_features,
                                      scale_pos_weight=float(spw))

    # ---------------------------------------------------------------- 1. hyperparameter grid
    print("Grid search ...")
    search = GridSearchCV(
        tx.build_xgboost_model(config, spw), config.param_grid,
        scoring=config.tune_scoring, cv=cv, n_jobs=config.n_jobs,
    ).fit(X_train, y_train)
    grid = pd.DataFrame(search.cv_results_)[[
        "param_clf__max_depth", "param_clf__learning_rate", "param_clf__n_estimators",
        "mean_test_score", "std_test_score",
    ]]
    grid.columns = ["max_depth", "learning_rate", "n_estimators", "cv_pr_auc", "cv_std"]
    grid = grid.sort_values("cv_pr_auc", ascending=False)

    # Reference: the previous deep-tree default (cfg.XGB_REPORT_REFERENCE_DEPTH)
    deep_cv = cross_val_score(
        tx.build_xgboost_model(replace(config, max_depth=cfg.XGB_REPORT_REFERENCE_DEPTH), spw), X_train, y_train,
        scoring=config.tune_scoring, cv=cv, n_jobs=config.n_jobs,
    )
    metrics["grid"] = grid.to_dict(orient="records")
    metrics["best_params"] = {k.removeprefix("clf__"): v for k, v in search.best_params_.items()}
    metrics["best_cv_pr_auc"] = float(search.best_score_)
    metrics["depth6_cv_pr_auc"] = float(deep_cv.mean())

    rp.plot_cv_grid(
        grid.assign(setting=lambda g: "lr=" + g.learning_rate.astype(str) + ", trees=" + g.n_estimators.astype(str)),
        x="max_depth", hue="setting",
        reference=deep_cv.mean(),
        reference_label=f"max_depth={cfg.XGB_REPORT_REFERENCE_DEPTH} reference ({deep_cv.mean():.3f})",
        ylim=(grid.cv_pr_auc.min() - 0.01, grid.cv_pr_auc.max() + 0.005),
        title=f"Cross-validated PR-AUC by Hyperparameter Setting (training set, {cv.n_splits} time-ordered folds)",
        xlabel="max_depth", fig_dir=FIG_DIR,
    )

    # ---------------------------------------------------------------- 2. final model
    print("Final model (best params + threshold tuning) ...")
    final_config = replace(config, tune=False, **metrics["best_params"])
    model = tx.fit_model(final_config, X_train, y_train)
    section, pred = rp.final_model_section(model, X_test, y_test, NAME, FIG_DIR)
    metrics.update(section)

    # ---------------------------------------------------------------- 3. feature importance
    gain = tx.report_gain_importance(model)
    perm = evaluate.report_permutation_importance(
        model, X_test, y_test, scoring=config.tune_scoring,
        n_repeats=config.importance_repeats, random_state=config.random_state,
    )
    metrics["gain_importance"] = gain.sort_values(ascending=False).to_dict()
    metrics["permutation_importance"] = perm["perm_mean"].to_dict()
    rp.plot_importance_pair(gain, "Gain Importance (share of total gain)", "Share of gain", perm, FIG_DIR)

    effects = rp.plot_feature_effects(model, X_train, config.numeric_features, FIG_DIR)
    metrics["feature_effect_range"] = rp.effect_ranges(effects)

    # ---------------------------------------------------------------- 4. error analysis
    metrics.update(rp.recall_by_case(pipe.test_rows(), y_test, pred, FIG_DIR))

    # ---------------------------------------------------------------- 5. why the leakage guard exists
    # Same class balancing as the real model, so the comparison differs only in the inputs.
    leak_model = XGBClassifier(max_depth=config.max_depth, n_estimators=config.n_estimators,
                               learning_rate=config.learning_rate, scale_pos_weight=spw,
                               random_state=config.random_state, n_jobs=config.n_jobs)
    metrics["leaky_model"] = rp.leaky_model_scores(
        leak_model, rp.leaky_frame(pipe.cleaned, config.numeric_features), pipe.split)

    rp.write_metrics(metrics, cfg.XGB_METRICS_FILE)


if __name__ == "__main__":
    main()
