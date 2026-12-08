"""
Generate the figures and numbers behind docs/XGBoost/XGBoost_Presentation.md.

The model is trained exactly as in train_xgboost.py (same split, grid, threshold tuning),
but the grid-search results, curves and error analysis are also saved for the report.

Outputs:
    docs/XGBoost/xgboost_figures/*.png    figures
    docs/XGBoost/xgboost_metrics.json     every number quoted in the presentation

Usage (from the repository root):
    python src/xgboost_report.py
"""

import json
import os
from dataclasses import replace

import matplotlib
matplotlib.use("Agg")  # write files only, no windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve,
)
from sklearn.model_selection import GridSearchCV, cross_val_score
from xgboost import XGBClassifier

import config as cfg
import data_pipeline
import evaluate
import report_plots as rp
import train_xgboost as tx
import utils as u
from evaluate import scores_at

FIG_DIR = cfg.XGB_FIGURE_DIR


def save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"{name}.png"), dpi=110)
    plt.close(fig)
    print(f"  saved {name}.png")


def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    sns.set_theme(style="whitegrid")
    metrics: dict = {}

    pipe = data_pipeline.DataPipeline()   # one load + clean, shared by every section below
    X_train, X_test, y_train, y_test = pipe.split
    config = tx.XGBConfig()
    spw = (y_train == 0).sum() / (y_train == 1).sum()
    cv = u.make_cv(config.cv_folds)   # the same time-ordered folds as the training script
    metrics["data"] = {
        "train_rows": len(X_train), "test_rows": len(X_test),
        "test_positives": int(y_test.sum()), "test_positive_rate": float(y_test.mean()),
        "scale_pos_weight": float(spw),
        "features": config.numeric_features,
    }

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

    fig, ax = plt.subplots(figsize=(10, 5))
    grid_plot = grid.assign(setting=lambda g: "lr=" + g.learning_rate.astype(str) + ", trees=" + g.n_estimators.astype(str))
    sns.barplot(data=grid_plot, x="max_depth", y="cv_pr_auc", hue="setting", ax=ax)
    ax.axhline(deep_cv.mean(), color="red", linestyle="--", label=f"max_depth={cfg.XGB_REPORT_REFERENCE_DEPTH} reference ({deep_cv.mean():.3f})")
    ax.set_ylim(grid.cv_pr_auc.min() - 0.01, grid.cv_pr_auc.max() + 0.005)
    ax.set_title(f"Cross-validated PR-AUC by Hyperparameter Setting (training set, {cv.n_splits} time-ordered folds)")
    ax.set_xlabel("max_depth")
    ax.set_ylabel("CV PR-AUC")
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "01_hyperparameter_grid_cv_pr_auc")

    # ---------------------------------------------------------------- 2. final model
    print("Final model (best params + threshold tuning) ...")
    final_config = replace(config, tune=False, **metrics["best_params"])
    model = tx.fit_model(final_config, X_train, y_train)
    threshold = float(model.best_threshold_)
    proba = model.predict_proba(X_test)[:, 1]
    pred = model.predict(X_test)

    test = evaluate.evaluate(model, X_test, y_test, name="XGBoost")
    metrics["test"] = {k: float(v) for k, v in test.items() if k != "model"}
    # Report only (not a headline metric): quoted in the presentation to show why accuracy misleads.
    metrics["test"]["accuracy"] = float(accuracy_score(y_test, pred))
    metrics["threshold_cv_mcc"] = float(model.best_score_)
    metrics["at_tuned_threshold"] = scores_at(y_test, proba, threshold)
    metrics["at_default_threshold"] = scores_at(y_test, proba, cfg.DEFAULT_THRESHOLD)
    cm = confusion_matrix(y_test, pred)
    metrics["confusion_matrix"] = cm.tolist()

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(6, 5))
    labels = np.array([[f"{v:,}\n({v / cm.sum() * 100:.1f}%)" for v in row] for row in cm])
    sns.heatmap(cm, annot=labels, fmt="", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["No maintenance", "Maintenance"], yticklabels=["No maintenance", "Maintenance"])
    ax.set_title(f"Confusion Matrix (test set, threshold {threshold:.3f})")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    save(fig, "02_confusion_matrix")

    # PR curve
    prec, rec, thr = precision_recall_curve(y_test, proba)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(rec, prec, label=f"XGBoost (PR-AUC = {metrics['test']['pr_auc']:.3f})")
    ax.axhline(y_test.mean(), color="grey", linestyle="--", label=f"Random classifier ({y_test.mean():.3f})")
    for t, marker, name in [(threshold, "o", f"Tuned threshold {threshold:.3f}"), (cfg.DEFAULT_THRESHOLD, "s", f"Default threshold {cfg.DEFAULT_THRESHOLD}")]:
        s = scores_at(y_test, proba, t)
        ax.plot(s["recall"], s["precision"], marker, markersize=9, label=f"{name}")
    ax.set_title("Precision-Recall Curve (test set)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="upper right")
    save(fig, "03_precision_recall_curve")

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, proba)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, label=f"XGBoost (ROC-AUC = {metrics['test']['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], color="grey", linestyle="--", label="Random classifier (0.500)")
    ax.set_title("ROC Curve (test set)")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.legend(loc="lower right")
    save(fig, "04_roc_curve")

    # Threshold trade-off
    grid_t = np.round(np.arange(0.05, 1.0, 0.01), 2)
    curve = pd.DataFrame([scores_at(y_test, proba, t) for t in grid_t])
    fig, ax = plt.subplots(figsize=(10, 5))
    for col in ["precision", "recall", "f1", "mcc"]:
        ax.plot(curve.threshold, curve[col], label=col.upper() if col == "mcc" else col.capitalize())
    ax.axvline(cfg.DEFAULT_THRESHOLD, color="grey", linestyle=":", label=f"Default {cfg.DEFAULT_THRESHOLD}")
    ax.axvline(threshold, color="red", linestyle="--", label=f"Tuned (CV MCC) {threshold:.3f}")
    ax.set_title("Metrics vs Decision Threshold (test set)")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Score")
    ax.legend(loc="lower left")
    save(fig, "05_threshold_tradeoff")

    # Probability distribution
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(x=proba, hue=y_test.map({0: "No maintenance", 1: "Maintenance"}).values,
                 bins=50, element="step", stat="count", common_norm=False, ax=ax)
    ax.axvline(threshold, color="red", linestyle="--", label=f"Tuned threshold {threshold:.3f}")
    ax.set_yscale("log")
    ax.set_title("Predicted Maintenance Probability by Actual Class (test set, log scale)")
    ax.set_xlabel("Predicted probability of maintenance")
    ax.set_ylabel("Records (log scale)")
    save(fig, "06_probability_distribution")

    # ---------------------------------------------------------------- 3. feature importance
    gain = tx.report_gain_importance(model)
    perm = evaluate.report_permutation_importance(
        model, X_test, y_test, scoring=config.tune_scoring,
        n_repeats=config.importance_repeats, random_state=config.random_state,
    )
    metrics["gain_importance"] = gain.sort_values(ascending=False).to_dict()
    metrics["permutation_importance"] = perm["perm_mean"].to_dict()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    g = gain.sort_values(ascending=False)
    sns.barplot(x=g.values, y=g.index, ax=axes[0])
    axes[0].set_title("Gain Importance (share of total gain)")
    axes[0].set_xlabel("Share of gain")
    p = perm.sort_values("perm_mean", ascending=False)
    axes[1].barh(p.index, p.perm_mean, xerr=p.perm_std, color=sns.color_palette()[1])
    axes[1].invert_yaxis()
    axes[1].set_title("Permutation Importance (drop in test PR-AUC)")
    axes[1].set_xlabel("Decrease in PR-AUC when shuffled")
    save(fig, "07_feature_importance")

    effects = rp.plot_feature_effects(model, X_train, config.numeric_features, FIG_DIR)
    metrics["feature_effect_range"] = {
        col: {"min_avg_proba": min(e["avg_proba"]), "max_avg_proba": max(e["avg_proba"])}
        for col, e in effects.items()
    }

    # ---------------------------------------------------------------- 4. error analysis
    raw = pipe.test_rows()
    case = np.select(
        [
            (raw["high_temperature_flag"] == 1) | (raw["high_vibration_flag"] == 1),
            raw["temperature"].isna() & raw["anomaly_flag"],
        ],
        [rp.EXTREME, rp.HIDDEN],
        default=rp.NO_SIGNAL,
    )
    case = pd.Series(case, index=X_test.index)
    positives = y_test == 1
    by_case = (
        pd.DataFrame({"case": case[positives], "caught": pred[positives.values] == 1})
        .groupby("case")["caught"].agg(maintenance_cases="size", caught="sum")
    )
    by_case["recall"] = by_case["caught"] / by_case["maintenance_cases"]
    by_case = by_case.reindex([rp.EXTREME, rp.HIDDEN, rp.NO_SIGNAL])
    metrics["recall_by_case"] = by_case.reset_index().to_dict(orient="records")
    false_pos = (pred == 1) & (y_test.values == 0)
    metrics["false_positives"] = int(false_pos.sum())

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(by_case.index, by_case["recall"] * 100, color=sns.color_palette()[:3])
    for bar, (_, row) in zip(bars, by_case.iterrows()):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{row.recall * 100:.1f}%\n({int(row.caught):,} of {int(row.maintenance_cases):,})",
                ha="center", va="bottom")
    ax.set_ylim(0, 115)
    ax.set_title("Recall by Type of Maintenance Case (test set)")
    ax.set_ylabel("Maintenance cases caught (%)")
    save(fig, "08_recall_by_case_type")

    # ---------------------------------------------------------------- 5. why the leakage guard exists
    # Deliberately bypasses check_no_leakage to show what leaky columns would do.
    leaky = pipe.cleaned[config.numeric_features + sorted(data_pipeline.LEAKY_COLUMNS)].copy()
    for col in ["machine_status", "failure_type"]:
        leaky[col] = leaky[col].cat.codes
    leaky["anomaly_flag"] = leaky["anomaly_flag"].astype(int)
    # Same class balancing as the real model, so the comparison differs only in the inputs.
    leak_model = XGBClassifier(max_depth=config.max_depth, n_estimators=config.n_estimators,
                               learning_rate=config.learning_rate, scale_pos_weight=spw,
                               random_state=config.random_state, n_jobs=config.n_jobs)
    leak_model.fit(leaky.loc[X_train.index], y_train)
    leak_proba = leak_model.predict_proba(leaky.loc[X_test.index])[:, 1]
    metrics["leaky_model"] = {
        "pr_auc": average_precision_score(y_test, leak_proba),
        "roc_auc": roc_auc_score(y_test, leak_proba),
        **scores_at(y_test, leak_proba, cfg.DEFAULT_THRESHOLD),
    }

    with open(cfg.XGB_METRICS_FILE, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=float)
    print(f"Metrics written to {cfg.XGB_METRICS_FILE}")


if __name__ == "__main__":
    main()
