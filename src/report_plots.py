"""
Figures and numbers shared by the per-model report scripts (logisticregression_report.py,
randomforest_report.py, xgboost_report.py).

Each report trains its model exactly as its train_*.py script does, then uses these helpers
to draw the same set of figures and collect the same metrics, so the three presentations in
docs/<Model>/ can be read side by side. Every figure is saved as a PNG in the report's
figures folder; every number is collected into a dict that write_metrics() saves as JSON.
"""

import json
import os

import matplotlib
matplotlib.use("Agg")  # write files only, no windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, precision_recall_curve,
    roc_auc_score, roc_curve,
)

import config as cfg
import data_pipeline
import evaluate
from evaluate import scores_at

# Built from the config thresholds, so the label follows them if they change.
EXTREME = f"Extreme reading (>{cfg.HIGH_TEMPERATURE_THRESHOLD:g}°C or >{cfg.HIGH_VIBRATION_THRESHOLD:g} mm/s)"
HIDDEN = "Anomaly hidden by missing temperature"
NO_SIGNAL = "No sensor signal"


# ----------------------------------------------------------------------------- report set-up

def start_report(fig_dir: str) -> None:
    """Create a report's figure folder and set the figure style.

    Args:
        fig_dir: The model's figure folder (cfg.LOGREG_FIGURE_DIR, cfg.RF_FIGURE_DIR or
            cfg.XGB_FIGURE_DIR); its metrics file is written next to it.
    """
    os.makedirs(fig_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")


def save(fig: plt.Figure, fig_dir: str, name: str) -> None:
    """Save `fig` as <fig_dir>/<name>.png and close it."""
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, f"{name}.png"), dpi=110)
    plt.close(fig)
    print(f"  saved {name}.png")


def write_metrics(metrics: dict, path: str) -> None:
    """Write the report's numbers to `path` as indented JSON (numpy numbers become floats)."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=float)
    print(f"Metrics written to {path}")


def data_summary(X_train: pd.DataFrame, X_test: pd.DataFrame, y_test: pd.Series, features: list,
                 **extra) -> dict:
    """Row counts, test positives and features used, for the report's "data" section.

    Any `extra` items (e.g. XGBoost's scale_pos_weight) are added before "features".
    """
    return {
        "train_rows": len(X_train), "test_rows": len(X_test),
        "test_positives": int(y_test.sum()), "test_positive_rate": float(y_test.mean()),
        **extra,
        "features": features,
    }


# ----------------------------------------------------------------------------- tuning

def plot_cv_grid(grid: pd.DataFrame, x: str, hue: str, reference: float, reference_label: str,
                 ylim: tuple[float, float], title: str, xlabel: str, fig_dir: str,
                 file_name: str = "01_hyperparameter_grid_cv_pr_auc") -> None:
    """Bar chart of the cross-validated PR-AUC of every grid setting, with a reference line.

    Args:
        grid: One row per setting, with a "cv_pr_auc" column, the `x` column and the `hue`
            column (the setting's other parameters, as a label).
        reference: Score drawn as a red dashed line (e.g. a reference model or the chosen setting).
        ylim: y-axis limits, so the small differences between settings stay visible.
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=grid, x=x, y="cv_pr_auc", hue=hue, ax=ax)
    ax.axhline(reference, color="red", linestyle="--", label=reference_label)
    ax.set_ylim(*ylim)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("CV PR-AUC")
    ax.legend(fontsize=8, loc="lower right")
    save(fig, fig_dir, file_name)


# ----------------------------------------------------------------------------- final model

def final_model_section(model: BaseEstimator, X_test: pd.DataFrame, y_test: pd.Series,
                        name: str, fig_dir: str) -> tuple[dict, np.ndarray]:
    """Evaluate the final (threshold-tuned) model on the test set and draw its standard figures.

    Draws the confusion matrix, precision-recall curve, ROC curve, threshold trade-off and
    probability distribution (figures 02-06).

    Args:
        model: The fitted model, a TunedThresholdClassifierCV (it has best_threshold_).
        name: The model's display name, used in labels and the printed report.

    Returns:
        (section, pred): the metrics to add to the report ("test", "threshold_cv_mcc",
        "at_tuned_threshold", "at_default_threshold", "confusion_matrix"), and the model's
        0/1 test predictions.
    """
    threshold = float(model.best_threshold_)
    proba = model.predict_proba(X_test)[:, 1]
    pred = model.predict(X_test)

    test = evaluate.evaluate(model, X_test, y_test, name=name)
    section = {"test": {k: float(v) for k, v in test.items() if k != "model"}}
    # Report only (not a headline metric): quoted in the presentations to show why accuracy misleads.
    section["test"]["accuracy"] = float(accuracy_score(y_test, pred))
    section["threshold_cv_mcc"] = float(model.best_score_)
    section["at_tuned_threshold"] = scores_at(y_test, proba, threshold)
    section["at_default_threshold"] = scores_at(y_test, proba, cfg.DEFAULT_THRESHOLD)

    section["confusion_matrix"] = plot_confusion_matrix(y_test, pred, threshold, fig_dir)
    plot_pr_curve(y_test, proba, threshold, section["test"]["pr_auc"], name, fig_dir)
    plot_roc_curve(y_test, proba, section["test"]["roc_auc"], name, fig_dir)
    plot_threshold_tradeoff(y_test, proba, fig_dir, [(threshold, "Tuned (CV MCC)")])
    plot_probability_distribution(y_test, proba, threshold, fig_dir)
    return section, pred


def plot_confusion_matrix(y_test: pd.Series, pred: np.ndarray, threshold: float, fig_dir: str) -> list:
    """Heatmap of the test-set confusion matrix (counts and share of all rows).

    Returns:
        The matrix as a nested list [[TN, FP], [FN, TP]].
    """
    cm = confusion_matrix(y_test, pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    labels = np.array([[f"{v:,}\n({v / cm.sum() * 100:.1f}%)" for v in row] for row in cm])
    sns.heatmap(cm, annot=labels, fmt="", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["No maintenance", "Maintenance"], yticklabels=["No maintenance", "Maintenance"])
    ax.set_title(f"Confusion Matrix (test set, threshold {threshold:.3f})")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    save(fig, fig_dir, "02_confusion_matrix")
    return cm.tolist()


def plot_pr_curve(y_test: pd.Series, proba: np.ndarray, threshold: float, pr_auc: float,
                  model_name: str, fig_dir: str, threshold_label: str = "Tuned threshold") -> None:
    """Precision-recall curve with the random-classifier baseline and the operating points at
    the model's threshold and (if different) cfg.DEFAULT_THRESHOLD."""
    prec, rec, _ = precision_recall_curve(y_test, proba)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(rec, prec, label=f"{model_name} (PR-AUC = {pr_auc:.3f})")
    ax.axhline(y_test.mean(), color="grey", linestyle="--", label=f"Random classifier ({y_test.mean():.3f})")
    points = [(threshold, "o", f"{threshold_label} {threshold:.3f}")]
    if not np.isclose(threshold, cfg.DEFAULT_THRESHOLD):
        points.append((cfg.DEFAULT_THRESHOLD, "s", f"Default threshold {cfg.DEFAULT_THRESHOLD}"))
    for t, marker, name in points:
        s = scores_at(y_test, proba, t)
        ax.plot(s["recall"], s["precision"], marker, markersize=9, label=name)
    ax.set_title("Precision-Recall Curve (test set)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="upper right")
    save(fig, fig_dir, "03_precision_recall_curve")


def plot_roc_curve(y_test: pd.Series, proba: np.ndarray, roc_auc: float, model_name: str, fig_dir: str) -> None:
    """ROC curve with the random-classifier diagonal."""
    fpr, tpr, _ = roc_curve(y_test, proba)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, label=f"{model_name} (ROC-AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], color="grey", linestyle="--", label="Random classifier (0.500)")
    ax.set_title("ROC Curve (test set)")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.legend(loc="lower right")
    save(fig, fig_dir, "04_roc_curve")


def plot_threshold_tradeoff(y_test: pd.Series, proba: np.ndarray, fig_dir: str,
                            marks: list[tuple[float, str]]) -> None:
    """Precision / recall / F1 / MCC over a sweep of thresholds; `marks` = [(threshold, label)] lines."""
    grid_t = np.round(np.arange(0.05, 1.0, 0.01), 2)
    curve = pd.DataFrame([scores_at(y_test, proba, t) for t in grid_t])
    fig, ax = plt.subplots(figsize=(10, 5))
    for col in ["precision", "recall", "f1", "mcc"]:
        ax.plot(curve.threshold, curve[col], label=col.upper() if col == "mcc" else col.capitalize())
    ax.axvline(cfg.DEFAULT_THRESHOLD, color="grey", linestyle=":", label=f"Default {cfg.DEFAULT_THRESHOLD}")
    for t, label in marks:
        ax.axvline(t, color="red", linestyle="--", label=f"{label} {t:.3f}")
    ax.set_title("Metrics vs Decision Threshold (test set)")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Score")
    ax.legend(loc="lower left")
    save(fig, fig_dir, "05_threshold_tradeoff")


def plot_probability_distribution(y_test: pd.Series, proba: np.ndarray, threshold: float,
                                  fig_dir: str, threshold_label: str = "Tuned threshold") -> None:
    """Histogram (log scale) of the predicted probabilities per actual class, with the threshold."""
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(x=proba, hue=y_test.map({0: "No maintenance", 1: "Maintenance"}).values,
                 bins=50, element="step", stat="count", common_norm=False, ax=ax)
    ax.axvline(threshold, color="red", linestyle="--", label=f"{threshold_label} {threshold:.3f}")
    ax.set_yscale("log")
    ax.set_title("Predicted Maintenance Probability by Actual Class (test set, log scale)")
    ax.set_xlabel("Predicted probability of maintenance")
    ax.set_ylabel("Records (log scale)")
    save(fig, fig_dir, "06_probability_distribution")


# ----------------------------------------------------------------------------- feature importance

def plot_permutation_importance(perm: pd.DataFrame, ax: plt.Axes, color=None) -> None:
    """Horizontal bars of the drop in test PR-AUC per shuffled column, with its spread, on `ax`."""
    p = perm.sort_values("perm_mean", ascending=False)
    ax.barh(p.index, p.perm_mean, xerr=p.perm_std, color=color or sns.color_palette()[1])
    ax.invert_yaxis()
    ax.set_title("Permutation Importance (drop in test PR-AUC)")
    ax.set_xlabel("Decrease in PR-AUC when shuffled")


def plot_importance_pair(model_importance: pd.Series, title: str, xlabel: str,
                         perm: pd.DataFrame, fig_dir: str) -> None:
    """Two panels: the model's own importance (e.g. gain, impurity) and permutation importance.

    The left panel shows what the model *uses* during training, the right what it *needs* on
    the test set. Saved as 07_feature_importance.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    g = model_importance.sort_values(ascending=False)
    sns.barplot(x=g.values, y=g.index, ax=axes[0])
    axes[0].set_title(title)
    axes[0].set_xlabel(xlabel)
    plot_permutation_importance(perm, axes[1])
    save(fig, fig_dir, "07_feature_importance")


def plot_feature_effects(model, X_train: pd.DataFrame, features: list, fig_dir: str,
                         n_rows: int = 2000, n_points: int = 60, random_state: int = cfg.RANDOM_STATE) -> dict:
    """Partial dependence: the average predicted probability as one feature is swept across its
    range while every other column keeps its real values (on a sample of training rows).

    Shows the shape the model learned per feature, e.g. a step at 90°C. Computed by hand
    rather than with sklearn's partial_dependence so missing temperatures in the other
    rows are passed through unchanged. 0/1 columns (the threshold flags, temperature_missing)
    are only set to 0 and 1, since values in between never occur.

    Returns:
        {feature: {"values": [...], "avg_proba": [...]}}, one curve per feature.
    """
    sample = X_train.sample(n=min(n_rows, len(X_train)), random_state=random_state)
    effects = {}
    fig, axes = plt.subplots(1, len(features), figsize=(4 * len(features), 4), sharey=True)
    for ax, col in zip(np.atleast_1d(axes), features):
        binary = set(X_train[col].dropna().unique()) <= {0, 1}
        if binary:
            values = np.array([0.0, 1.0])
        else:
            values = np.linspace(X_train[col].quantile(0.001), X_train[col].max(), n_points)
        avg = []
        for v in values:
            swept = sample.copy()
            swept[col] = v
            avg.append(float(model.predict_proba(swept)[:, 1].mean()))
        effects[col] = {"values": values.tolist(), "avg_proba": avg}
        if binary:
            ax.plot(values, avg, "o-")
            ax.set_xticks([0, 1])
            ax.set_xlim(-0.3, 1.3)
        else:
            ax.plot(values, avg)
        ax.set_title(col)
        ax.set_xlabel(col)
    np.atleast_1d(axes)[0].set_ylabel("Average predicted probability")
    fig.suptitle("Learned Effect of Each Feature (partial dependence, training sample)")
    save(fig, fig_dir, "09_learned_feature_effects")
    return effects


def effect_ranges(effects: dict) -> dict:
    """The lowest and highest average probability of each partial-dependence curve."""
    return {
        col: {"min_avg_proba": min(e["avg_proba"]), "max_avg_proba": max(e["avg_proba"])}
        for col, e in effects.items()
    }


# ----------------------------------------------------------------------------- error analysis

def recall_by_case(test_rows: pd.DataFrame, y_test: pd.Series, pred: np.ndarray, fig_dir: str) -> dict:
    """Split the test-set maintenance cases by whether the sensors show them, and plot recall per group.

    Args:
        test_rows: Every cleaned column for the test rows, in the same order as y_test and
            pred (DataPipeline.test_rows()). Needed for anomaly_flag, which the model never sees.

    Returns:
        {"recall_by_case": one record per case type, "false_positives": number of false alarms}.
    """
    raw = test_rows
    case = np.select(
        [
            (raw["high_temperature_flag"] == 1) | (raw["high_vibration_flag"] == 1),
            raw["temperature"].isna() & raw["anomaly_flag"],
        ],
        [EXTREME, HIDDEN],
        default=NO_SIGNAL,
    )
    case = pd.Series(case, index=test_rows.index)
    positives = y_test == 1
    by_case = (
        pd.DataFrame({"case": case[positives], "caught": pred[positives.values] == 1})
        .groupby("case")["caught"].agg(maintenance_cases="size", caught="sum")
    )
    by_case["recall"] = by_case["caught"] / by_case["maintenance_cases"]
    by_case = by_case.reindex([EXTREME, HIDDEN, NO_SIGNAL])

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(by_case.index, by_case["recall"] * 100, color=sns.color_palette()[:3])
    for bar, (_, row) in zip(bars, by_case.iterrows()):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{row.recall * 100:.1f}%\n({int(row.caught):,} of {int(row.maintenance_cases):,})",
                ha="center", va="bottom")
    ax.set_ylim(0, 115)
    ax.set_title("Recall by Type of Maintenance Case (test set)")
    ax.set_ylabel("Maintenance cases caught (%)")
    save(fig, fig_dir, "08_recall_by_case_type")

    false_pos = (pred == 1) & (y_test.values == 0)
    return {
        "recall_by_case": by_case.reset_index().to_dict(orient="records"),
        "false_positives": int(false_pos.sum()),
    }


# ----------------------------------------------------------------------------- leakage demonstration

def leaky_frame(cleaned: pd.DataFrame, numeric_features: list) -> pd.DataFrame:
    """All rows, with the sensor features plus the leaky derived columns encoded as numbers.

    Deliberately bypasses data_pipeline.check_no_leakage, to show what the guard prevents.

    Args:
        cleaned: The full cleaned frame (DataPipeline.cleaned). It is not modified.
        numeric_features: Sensor columns to keep alongside the leaky ones.
    """
    leaky = cleaned[numeric_features + sorted(data_pipeline.LEAKY_COLUMNS)].copy()
    for col in ["machine_status", "failure_type"]:
        leaky[col] = leaky[col].cat.codes
    leaky["anomaly_flag"] = leaky["anomaly_flag"].astype(int)
    return leaky


def leaky_model_scores(leak_model: BaseEstimator, leaky: pd.DataFrame, split) -> dict:
    """Fit a model on the leaky frame's training rows and score it on its test rows.

    Shows what the leakage guard prevents: with the leaky columns, any model scores
    (almost) perfectly, because those columns are part of how the label is defined.

    Args:
        leak_model: An unfitted classifier or pipeline that accepts the leaky frame.
        leaky: leaky_frame() output, indexed like the cleaned data.
        split: The DataPipeline split, whose row indices select the train and test rows.

    Returns:
        PR-AUC, ROC-AUC and the scores_at() metrics at cfg.DEFAULT_THRESHOLD.
    """
    X_train, X_test, y_train, y_test = split
    leak_model.fit(leaky.loc[X_train.index], y_train)
    leak_proba = leak_model.predict_proba(leaky.loc[X_test.index])[:, 1]
    return {
        "pr_auc": average_precision_score(y_test, leak_proba),
        "roc_auc": roc_auc_score(y_test, leak_proba),
        **scores_at(y_test, leak_proba, cfg.DEFAULT_THRESHOLD),
    }
