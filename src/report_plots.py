"""
Figures and numbers shared by the per-model report scripts
(logisticregression_report.py, randomforest_report.py).

Each function draws one figure in the same style as docs/XGBoost/xgboost_figures, so the
three model presentations can be read side by side.
"""

import json
import os

import matplotlib
matplotlib.use("Agg")  # write files only, no windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

import config as cfg
import data_pipeline
from evaluate import scores_at

# Built from the config thresholds, so the label follows them if they change.
EXTREME = f"Extreme reading (>{cfg.HIGH_TEMPERATURE_THRESHOLD:g}°C or >{cfg.HIGH_VIBRATION_THRESHOLD:g} mm/s)"
HIDDEN = "Anomaly hidden by missing temperature"
NO_SIGNAL = "No sensor signal"


def save(fig: plt.Figure, fig_dir: str, name: str) -> None:
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, f"{name}.png"), dpi=110)
    plt.close(fig)
    print(f"  saved {name}.png")


def write_metrics(metrics: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=float)
    print(f"Metrics written to {path}")


def data_summary(X_train: pd.DataFrame, X_test: pd.DataFrame, y_test: pd.Series, features: list) -> dict:
    return {
        "train_rows": len(X_train), "test_rows": len(X_test),
        "test_positives": int(y_test.sum()), "test_positive_rate": float(y_test.mean()),
        "features": features,
    }


def plot_confusion_matrix(y_test: pd.Series, pred: np.ndarray, threshold: float, fig_dir: str) -> list:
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
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(x=proba, hue=y_test.map({0: "No maintenance", 1: "Maintenance"}).values,
                 bins=50, element="step", stat="count", common_norm=False, ax=ax)
    ax.axvline(threshold, color="red", linestyle="--", label=f"{threshold_label} {threshold:.3f}")
    ax.set_yscale("log")
    ax.set_title("Predicted Maintenance Probability by Actual Class (test set, log scale)")
    ax.set_xlabel("Predicted probability of maintenance")
    ax.set_ylabel("Records (log scale)")
    save(fig, fig_dir, "06_probability_distribution")


def plot_permutation_importance(perm: pd.DataFrame, ax: plt.Axes, color=None) -> None:
    p = perm.sort_values("perm_mean", ascending=False)
    ax.barh(p.index, p.perm_mean, xerr=p.perm_std, color=color or sns.color_palette()[1])
    ax.invert_yaxis()
    ax.set_title("Permutation Importance (drop in test PR-AUC)")
    ax.set_xlabel("Decrease in PR-AUC when shuffled")


def plot_feature_effects(model, X_train: pd.DataFrame, features: list, fig_dir: str,
                         n_rows: int = 2000, n_points: int = 60, random_state: int = cfg.RANDOM_STATE) -> dict:
    """Partial dependence: the average predicted probability as one feature is swept across its
    range while every other column keeps its real values (on a sample of training rows).

    Shows the shape the model learned per feature, e.g. a step at 90°C. Computed by hand
    rather than with sklearn's partial_dependence so missing temperatures in the other
    rows are passed through unchanged. 0/1 columns (the threshold flags, temperature_missing)
    are only set to 0 and 1, since values in between never occur.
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


def recall_by_case(test_rows: pd.DataFrame, y_test: pd.Series, pred: np.ndarray, fig_dir: str) -> dict:
    """Split the test-set maintenance cases by whether the sensors show them, and plot recall per group.

    Args:
        test_rows: Every cleaned column for the test rows, in the same order as y_test and
            pred (DataPipeline.test_rows()). Needed for anomaly_flag, which the model never sees.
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
