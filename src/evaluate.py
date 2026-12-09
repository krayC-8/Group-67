"""
Evaluation of the fitted models, normally on the held-out test set.

1. Shared helpers for the model scripts (train_*.py, xgboost_report.py):
   evaluate(), compute_scores(), scores_at(), report_permutation_importance().
2. Model comparison (bottom of this file): loads the models the train_*.py scripts saved
   in saved_model/, scores them all on the same test set next to the EDA's fixed rule as a
   baseline, and writes a comparison table (with bootstrap confidence intervals on PR AUC and
   the error cost), confusion matrices, ROC / precision-recall curves and a metric chart.
   No retraining.

Usage (from the repository root, after running the train_*.py scripts once):
    python src/evaluate.py                                   # compare every saved model
    python src/evaluate.py --models XGBoost "Random forest"  # only some of them
    python src/evaluate.py --out-dir docs/my_comparison --show

Training and tuning helpers live in utils.py.
"""

import argparse
import os
from dataclasses import dataclass
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, average_precision_score,
    precision_score, recall_score, f1_score, fbeta_score,
    matthews_corrcoef, balanced_accuracy_score, precision_recall_curve, roc_curve,
)

import config as cfg


def evaluate(model, X:pd.DataFrame, y:pd.Series, name:str="model") -> dict:
    """Print classification metrics for a fitted model and return the headline numbers.

    Every train_*.py script calls this on the same test set, so the returned dicts can be
    put side by side (e.g. pd.DataFrame([evaluate(...), evaluate(...)])) to compare models.

    Args:
        model: Fitted binary classifier with predict and predict_proba. If it is a
            TunedThresholdClassifierCV, predict uses the tuned threshold; otherwise cfg.DEFAULT_THRESHOLD.
        X, y: Held-out features and the true 0/1 labels (1 = maintenance needed).
        name: Label used in the printed header and stored under the "model" key.

    Returns:
        {"model": name, ...} plus the scores: pr_auc and roc_auc (threshold-free, from the
        probabilities) and recall, precision, f1, f2, mcc, balanced_accuracy (from the
        hard predictions at the model's decision threshold).
    """
    pred = model.predict(X)                   # hard 0/1 labels at the model's threshold
    proba = model.predict_proba(X)[:, 1]      # probability of the positive (maintenance) class

    print(f"=== {name}: test set ===")
    print("Confusion matrix (rows = actual, cols = predicted):")
    print(confusion_matrix(y, pred))
    print(classification_report(y, pred, digits=3))

    scores = compute_scores(y, pred, proba)
    for metric, value in scores.items():
        print(f"{metric:<18} {value:.3f}")

    return {"model": name, **scores}


def compute_scores(y:pd.Series, pred:np.ndarray, proba:np.ndarray) -> dict:
    """Return the project's headline metrics for one model's test-set predictions.

    Args:
        y: True 0/1 labels.
        pred: Hard 0/1 predictions at the model's decision threshold.
        proba: Predicted probability of the positive (maintenance) class.

    Returns:
        pr_auc and roc_auc (threshold-free, from proba) and recall, precision, f1, f2, mcc,
        balanced_accuracy (from pred), in that order.
    """
    # Why so many metrics: the data is imbalanced, so accuracy is misleading. PR AUC and
    # ROC AUC are threshold-free; the rest are measured at the chosen threshold.
    return {
        # Threshold-free: how well the predicted probabilities rank maintenance cases.
        "pr_auc":            average_precision_score(y, proba),
        "roc_auc":           roc_auc_score(y, proba),
        # At the model's decision threshold, for the maintenance (positive) class.
        "recall":            recall_score(y, pred), # the share of real cases caught.
        "precision":         precision_score(y, pred, zero_division=0), # the share of flagged cases that were real.
        "f1":                f1_score(y, pred),
        "f2":                fbeta_score(y, pred, beta=2),  # f2-score: recall weighted 2x 
        "mcc":               matthews_corrcoef(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred), # the average recall over both classes.
    }

# Scores a model at any threshold chosen also reports the number of alerts raised
def scores_at(y:pd.Series, proba:np.ndarray, threshold:float) -> dict:
    """Score the predictions you get by flagging every row with proba >= threshold.

    Useful for comparing cut-offs on the same model (e.g. the tuned threshold vs the default
    0.5) or for sweeping a grid of thresholds to plot the precision/recall trade-off.

    Args:
        y: True 0/1 labels.
        proba: Predicted probability of the positive class, e.g. model.predict_proba(X)[:, 1].
        threshold: Cut-off. Rows at or above it are predicted positive.

    Returns:
        {"threshold", "precision", "recall", "f1", "mcc", "flagged"}, where flagged is the
        number of rows predicted positive (how many alerts the cut-off would raise).
    """
    pred = (proba >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "mcc": matthews_corrcoef(y, pred),
        "flagged": int(pred.sum()),
    }

#   Shuffles one column at a time and measures the score drop
def report_permutation_importance(
    model:BaseEstimator,
    X:pd.DataFrame,
    y:pd.Series,
    scoring:str="average_precision",
    n_repeats:int=5,
    random_state:int=cfg.RANDOM_STATE,
) -> pd.DataFrame:
    """Print and return the drop in `scoring` when each input column is shuffled.

    Works on the raw input columns, so it applies to any model regardless of its
    preprocessing (engineered columns share the score of the column they come from).

    Args:
        model: Fitted model, or a wrapper such as TunedThresholdClassifierCV; it is called
            end to end, so preprocessing is included.
        X, y: Held-out data to measure on, normally the test set. On training data the
            scores show what the model memorised rather than what generalises.
        scoring: sklearn scorer name. Use a threshold-free metric (the default,
            average_precision) so the result does not depend on the tuned cut-off.
        n_repeats: Shuffles per column. The score drop is averaged over these.
        random_state: Seed for the shuffles.

    Returns:
        DataFrame indexed by input column with perm_mean (average score drop) and perm_std,
        sorted most important first. A value near 0 (or negative) means the model does not
        need that column.
    """
    # n_jobs=1: the model may already use all cores internally (e.g. XGBoost, n_jobs=-1),
    # and nesting parallel jobs would oversubscribe the CPU.
    perm = permutation_importance(
        model, X, y, scoring=scoring, n_repeats=n_repeats, random_state=random_state, n_jobs=1,
    )
    perm_df = pd.DataFrame(
        {"perm_mean": perm.importances_mean, "perm_std": perm.importances_std}, index=X.columns,
    ).sort_values("perm_mean", ascending=False)

    print(f"\nPermutation importance (drop in test {scoring}, per input column):")
    print(perm_df.round(4).to_string())
    return perm_df


# =========================================================================================
# Model comparison: python src/evaluate.py
# =========================================================================================

# Readable column names for the comparison table and charts (keys = compute_scores keys).
METRIC_LABELS: dict = {
    "pr_auc":            "PR AUC",
    "roc_auc":           "ROC AUC",
    "recall":            "Recall",
    "precision":         "Precision",
    "f1":                "F1",
    "f2":                "F2",
    "mcc":               "MCC",
    "balanced_accuracy": "Balanced accuracy",
}

# One fixed colour and line style per model, in cfg.MODEL_FILES order, so a model looks the
# same in every figure. Colours are the first three slots of a colour-blind-checked
# categorical palette; the line styles are a second cue for readers who cannot tell them apart.
MODEL_STYLES: list = [
    {"color": "#257de0", "linestyle": "-"},    # blue,   solid
    {"color": "#f47230", "linestyle": "--"},   # orange, dashed
    {"color": "#00b894", "linestyle": ":"},    # aqua,   dotted
]
BASELINE_STYLE = {"color": "#8c8c8c", "linestyle": "-."}   # grey, dash-dot: the rule, not a model
TEXT_COLOR = "#191919"
MUTED_COLOR = "#666666"     # reference lines (chance, base rate), axes
GRID_COLOR = "#e6e6e6"

# The fixed rule found in the EDA, scored as a baseline next to the models: flag a reading
# when either threshold flag is set (temperature > 90 or |vibration| > 80, see config.py).
# If the models only match it, that shows the rule is all the sensors can tell us.
RULE_NAME = "Rule baseline"
RULE_FLAGS = ["high_temperature_flag", "high_vibration_flag"]

# Extra table columns (not in METRIC_LABELS, so not in the bar chart).
CI_LOW, CI_HIGH = "PR AUC 95% CI low", "PR AUC 95% CI high"

# Why a cost column: a missed failure and a false alarm do not cost the same, so error
# counts alone say little about real impact. The costs are ASSUMED values set in
# config.py, not measured ones, and can be changed to fit the real business.
COST = "Cost per 1,000 readings"   # utils.error_cost with the costs in config.py; lower is better


@dataclass
class ModelResult:
    """Stores the results of evaluating a single model."""
    # Why a dataclass: keeps one model's predictions and scores together, so the plot and
    # report functions take a single list instead of many separate arguments.

    name: str
    threshold: float        # decision threshold used for the hard predictions
    proba: np.ndarray       # P(maintenance) per test row (0/1 for the rule)
    pred: np.ndarray        # 0/1 prediction per test row at `threshold`
    scores: dict            # compute_scores() output
    saved_at: datetime|None # when the model file was written (None for the rule)


def decision_threshold(model:BaseEstimator) -> float:
    """Returns best_threshold_ if the model was threshold-tuned, otherwise cfg.DEFAULT_THRESHOLD"""
    return float(getattr(model, "best_threshold_", cfg.DEFAULT_THRESHOLD))


def load_saved_models(names:list[str]|None=None) -> dict:
    """Load the models saved by the train_*.py scripts.

    Args:
        names: Display names from cfg.MODEL_FILES to load; None loads all of them.

    Returns:
        {name: fitted model} in cfg.MODEL_FILES order. Models that were never trained are
        skipped with a message saying which script to run.
    """
    import utils as u   # imported here: utils is only needed for the comparison 
                        # it avoids loading it for the helper-only use.

    models = {}
    for name in names or list(cfg.MODEL_FILES):
        try:
            models[name] = u.load_model(u.model_path(name))
        except FileNotFoundError as e:
            print(f"Skipping {name}: {e}")
    return models

# Runs every model on the same test data and packs the results into ModelResult objects.
def score_models(models:dict, X:pd.DataFrame, y:pd.Series) -> list[ModelResult]:
    """Predict with every model on the same data and score it with compute_scores()."""
    import utils as u

    results = []
    for name, model in models.items():
        proba = model.predict_proba(X)[:, 1]
        pred = model.predict(X)
        results.append(ModelResult(
            name=name,
            threshold=decision_threshold(model),
            proba=proba,
            pred=pred,
            scores=compute_scores(y, pred, proba),
            saved_at=datetime.fromtimestamp(os.path.getmtime(u.model_path(name))),
        ))
    return results

                                                            # if the models only match the rule, 
def score_rule(X:pd.DataFrame, y:pd.Series) -> ModelResult: # the rule is all the sensors can tell us.
    """Score the fixed EDA rule (RULE_FLAGS) as if it were a model.

    Its "probability" is the 0/1 prediction itself, so its PR and ROC AUC come from a single
    operating point. A reading with a missing temperature is not flagged for temperature.
    
    Score the fixed EDA rule (RULE_FLAGS) as if it were a model. 
    
    Reason: a model is only worth using if it beats a simple fixed rule. If the models only
    match this baseline, the rule is all the sensors can tell us.

   
    """
    pred = X[RULE_FLAGS].fillna(0).astype(bool).any(axis=1).astype(int).to_numpy()
    return ModelResult(name=RULE_NAME, threshold=cfg.DEFAULT_THRESHOLD, proba=pred.astype(float), pred=pred,
                       scores=compute_scores(y, pred, pred.astype(float)), saved_at=None)


def bootstrap_pr_auc(y:pd.Series, results:list[ModelResult], n_samples:int=cfg.BOOTSTRAP_SAMPLES, 
                     random_state:int=cfg.RANDOM_STATE) -> pd.DataFrame:
    """ 
    Resample the test rows with replacement and recompute every model's PR AUC.
    
    
    Resample the test rows with replacement many times and recompute each model's PR AUC.
    The independent resampling is done as due to our EDA finding of no autocorrelation

    All models are scored on the same resamples (a paired bootstrap), so the difference
    between two models is measured on identical rows. 

    reason: a single PR AUC number hides test-set noise. Resampling the test rows gives a
    range, so we can say whether a gap between two models is real or just luck.

    Returns:
        DataFrame with one column per model and one row per resample.
    """
    rng = np.random.default_rng(random_state)
    y = np.asarray(y)
    samples = {r.name: [] for r in results}
    for _ in range(n_samples):
        idx = rng.integers(0, len(y), len(y))
        for r in results:
            samples[r.name].append(average_precision_score(y[idx], r.proba[idx]))
    return pd.DataFrame(samples)


def pr_auc_differences(boot:pd.DataFrame, best:str) -> pd.DataFrame:
    """ For every other model, computes the 95% interval of the difference to the best model's PR AUC. 
    if the interval contains 0, the test set cannot tell the two apart.
    """
    rows = {}
    for name in boot.columns:
        if name == best:
            continue
        diff = boot[best] - boot[name]
        low, high = diff.quantile([0.025, 0.975])
        rows[name] = {"difference": diff.mean(), "low": low, "high": high,
                      "distinguishable": not (low <= 0 <= high)}
    return pd.DataFrame.from_dict(rows, orient="index")


def comparison_table(results:list[ModelResult], y:pd.Series, boot:pd.DataFrame) -> pd.DataFrame:
    """One row per model, with threshold, all metrics, the 95% PR AUC interval, 
    and COST: the error cost per 1,000 readings from utils.error_cost, 
    using the missed-failure and false-alarm costs in config.py. 
    
    Lower cost is better."""
    import utils as u

    rows = {}
    for r in results:
        low, high = boot[r.name].quantile([0.025, 0.975])
        rows[r.name] = {"Threshold": r.threshold,
                        **{METRIC_LABELS[k]: v for k, v in r.scores.items()},
                        CI_LOW: low, CI_HIGH: high,
                        COST: 1000 * u.error_cost(y, r.pred)}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("Model")


def _style(name:str) -> dict:
    """ Picks the model's colour, and returns the baseline style for anything not in cfg.MODEL_FILES"""
    if name not in cfg.MODEL_FILES:
        return BASELINE_STYLE
    return MODEL_STYLES[list(cfg.MODEL_FILES).index(name) % len(MODEL_STYLES)]


def _tidy_axes(ax:plt.Axes) -> None:
    """Removes the top and right frame and adds a light grid."""
    ax.grid(True, color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED_COLOR)
    ax.tick_params(colors=MUTED_COLOR, labelcolor=TEXT_COLOR)


def plot_confusion_matrices(results:list[ModelResult], y:pd.Series) -> plt.Figure:
    """Side-by-side confusion matrices: counts plus the share of each actual class."""
    fig, axes = plt.subplots(1, len(results), figsize=(4.2 * len(results), 4.2), squeeze=False)
    labels = ["No maintenance", "Maintenance"]
    for ax, r in zip(axes[0], results):
        cm = confusion_matrix(y, r.pred)
        row_share = cm / cm.sum(axis=1, keepdims=True)      # colour = share of the actual class
        ax.imshow(row_share, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ink = "white" if row_share[i, j] > 0.6 else TEXT_COLOR
                ax.text(j, i, f"{cm[i, j]:,}\n({row_share[i, j]:.1%})",
                        ha="center", va="center", color=ink, fontsize=11)
        ax.set_xticks([0, 1], labels)
        ax.set_yticks([0, 1], labels, rotation=90, va="center")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"{r.name}\n(threshold {r.threshold:.2f})", color=TEXT_COLOR)
    fig.suptitle("Confusion matrices on the test set (% = share of the actual class)", color=TEXT_COLOR)
    return fig


def plot_roc_curves(results:list[ModelResult], y:pd.Series) -> plt.Figure:
    """ROC curves of all models on one plot, with each model's operating point marked."""
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot([0, 1], [0, 1], color=MUTED_COLOR, linewidth=1, linestyle="--", label="Chance (AUC 0.5)")
    for r in results:
        style = _style(r.name)
        fpr, tpr, _ = roc_curve(y, r.proba)
        ax.plot(fpr, tpr, linewidth=2, **style, label=f"{r.name} (AUC {r.scores['roc_auc']:.3f})")
        cm = confusion_matrix(y, r.pred)
        ax.plot(cm[0, 1] / cm[0].sum(), cm[1, 1] / cm[1].sum(), "o", markersize=9,
                color=style["color"], markeredgecolor="white", markeredgewidth=2,
                zorder=3, clip_on=False)   # visible even on the axis edge
    _tidy_axes(ax)
    ax.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="False positive rate", ylabel="True positive rate (recall)")
    ax.set_title("ROC curves (dots = chosen decision threshold)", color=TEXT_COLOR)
    ax.legend(loc="lower right", frameon=False)
    return fig


def plot_pr_curves(results:list[ModelResult], y:pd.Series) -> plt.Figure:
    """Precision-recall curves of all models, with the base rate and operating points."""
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    base_rate = float(np.mean(y))
    ax.axhline(base_rate, color=MUTED_COLOR, linewidth=1, linestyle="--",
               label=f"Base rate ({base_rate:.1%} need maintenance)")
    for r in results:
        style = _style(r.name)
        precision, recall, _ = precision_recall_curve(y, r.proba)
        ax.plot(recall, precision, linewidth=2, **style, label=f"{r.name} (PR AUC {r.scores['pr_auc']:.3f})")
        ax.plot(r.scores["recall"], r.scores["precision"], "o", markersize=9,
                color=style["color"], markeredgecolor="white", markeredgewidth=2,
                zorder=3, clip_on=False)   # visible even on the axis edge
    _tidy_axes(ax)
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision")
    ax.set_title("Precision-recall curves (dots = chosen decision threshold)", color=TEXT_COLOR)
    ax.legend(loc="upper right", frameon=False)
    return fig


def plot_metric_bars(table:pd.DataFrame) -> plt.Figure:
    """Grouped bars: every metric, one bar per model. Exact values are in the table."""
    metrics = list(METRIC_LABELS.values())
    fig, ax = plt.subplots(figsize=(11, 4.8))
    x = np.arange(len(metrics))
    width = 0.8 / len(table)
    for i, (name, row) in enumerate(table.iterrows()):
        ax.bar(x + (i - (len(table) - 1) / 2) * width, row[metrics], width,
               color=_style(name)["color"], edgecolor="white", linewidth=2, label=name)
    _tidy_axes(ax)
    ax.grid(False, axis="x")
    ax.set_xticks(x, metrics)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score (higher is better)")
    ax.set_title("Test-set metrics by model", color=TEXT_COLOR)
    ax.legend(ncol=len(table), loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False)
    return fig


def _markdown_table(table:pd.DataFrame) -> str:
    """builds the report table with the best value of each metric in bold. 
    
    It merges the two CI columns into one [low, high] column, and for cost the best is the minimum.
    """
    table = table.copy()
    ci = "PR AUC 95% CI"
    table.insert(table.columns.get_loc(CI_LOW), ci,
                 [f"[{lo:.3f}, {hi:.3f}]" for lo, hi in zip(table[CI_LOW], table[CI_HIGH])])
    table = table.drop(columns=[CI_LOW, CI_HIGH])
    cols = list(table.columns)
    lines = ["| Model | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    for name, row in table.iterrows():
        cells = []
        for c in cols:
            if c == ci:
                cells.append(row[c])
                continue
            text = f"{row[c]:.1f}" if c == COST else f"{row[c]:.3f}"
            best = table[c].min() if c == COST else table[c].max()
            if c != "Threshold" and row[c] == best:
                text = f"**{text}**"
            cells.append(text)
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _differences_text(diffs:pd.DataFrame, best:str) -> str:
    """Writes the bootstrap results as sentences such as "a real difference" or "not distinguishable".."""
    lines = []
    for name, d in diffs.iterrows():
        verdict = "a real difference" if d.distinguishable else "not distinguishable (interval contains 0)"
        lines.append(f"- {best} minus {name}: {d.difference:+.4f} "
                     f"[{d.low:+.4f}, {d.high:+.4f}]: {verdict}")
    return "\n".join(lines)


def write_report(results:list[ModelResult], table:pd.DataFrame, diffs:pd.DataFrame, best:str,
                 figures:dict, out_dir:str, n_test:int) -> None:
    """Save the figures as PNG, the table as CSV, and a Markdown summary linking them.

    Every run overwrites the fixed file names, so rerunning never creates duplicates.
    PNGs in the figures folder that this run did not produce (e.g. from a figure that was
    renamed or removed since) are deleted, so the folder always matches the latest run.
    Keep other images out of that folder.
    """
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    current = {f"{file_name}.png" for file_name in figures}
    for old in os.listdir(fig_dir):
        if old.lower().endswith(".png") and old not in current:
            os.remove(os.path.join(fig_dir, old))
            print(f"  removed out-of-date figure {old}")
    for file_name, fig in figures.items():
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, f"{file_name}.png"), dpi=120)
    table.round(4).to_csv(os.path.join(out_dir, "model_comparison.csv"))

    trained = "\n".join(f"- {r.name}: `{cfg.MODEL_DIR}/{cfg.MODEL_FILES[r.name]}`, "
                        f"saved {r.saved_at:%Y-%m-%d %H:%M}" for r in results if r.saved_at)
    images = "\n\n".join(f"![{name}](figures/{name}.png)" for name in figures)
    md = f"""# Model comparison

Generated by `python src/evaluate.py` from the saved models (no retraining).
All models are scored on the same held-out test set ({n_test:,} rows, the latest 20% by time).
Best value per metric in **bold**. Threshold = the decision threshold each model uses (tuned
on time-ordered cross-validation over the training set; {cfg.DEFAULT_THRESHOLD} if not tuned).

- **{RULE_NAME}**: no model, just the fixed rule from the EDA: flag a reading when
  temperature > {cfg.HIGH_TEMPERATURE_THRESHOLD:g} or |vibration| > {cfg.HIGH_VIBRATION_THRESHOLD:g}.
  Its PR and ROC AUC come from that single yes/no cut.
- **PR AUC 95% CI**: bootstrap interval ({cfg.BOOTSTRAP_SAMPLES:,} resamples of the test rows).
- **{COST}**: {cfg.COST_MISSED_FAILURE:g} per missed maintenance case + {cfg.COST_FALSE_ALARM:g}
  per false alarm (assumed costs in `src/config.py`); lower is better.

{_markdown_table(table)}

## Are the PR AUC differences real?

Paired bootstrap: every model is scored on the same {cfg.BOOTSTRAP_SAMPLES:,} resamples, and the
difference to the best model ({best}) is taken on each one. 95% intervals:

{_differences_text(diffs, best)}

Models evaluated:
{trained}

{images}
"""
    with open(os.path.join(out_dir, "model_comparison.md"), "w", encoding="utf-8") as f:
        f.write(md)
    # Absolute paths, so they can be Ctrl+clicked in the VS Code terminal.
    print("\nReport written (Ctrl+click to open; in a .md file press Ctrl+Shift+V for the preview):")
    print(f"  {os.path.abspath(os.path.join(out_dir, 'model_comparison.md'))}")
    for file_name in figures:
        print(f"  {os.path.abspath(os.path.join(fig_dir, file_name + '.png'))}")


def run_comparison(names:list[str]|None=None, out_dir:str=cfg.COMPARISON_DIR, show:bool=False) -> pd.DataFrame:
    """
    1. Load saved models.
    2. Load the test set (same chronological split as training).
    3. Score the models, and add the rule baseline.
    4. Bootstrap PR AUC.
    5. Build the table and find the best model by PR AUC.
    6. Compute the paired differences.
    7. Draw the figures and write the report.

    Args:
        names: Models to compare (display names from cfg.MODEL_FILES); None = all saved ones.
        out_dir: Folder for the Markdown report, CSV table and figures.
        show: Also open the figures in windows.

    Returns:
        The comparison table (one row per model).
    """
    import data_pipeline   # imported here: only the comparison needs the data

    models = load_saved_models(names)
    if not models:
        raise SystemExit("No saved models found. Run the train_*.py scripts first.")

    # Same chronological split as training. Every model imputes inside its own pipeline.
    _, X_test, _, y_test = data_pipeline.load_train_test()
    results = score_models(models, X_test, y_test) + [score_rule(X_test, y_test)]
    print(f"\nBootstrapping PR AUC ({cfg.BOOTSTRAP_SAMPLES:,} resamples) ...")
    boot = bootstrap_pr_auc(y_test, results)
    table = comparison_table(results, y_test, boot)
    best = table["PR AUC"].idxmax()
    diffs = pr_auc_differences(boot, best)

    print("\n=== Model comparison: test set ===")
    print(table.round(3).to_string())
    print(f"\nPR AUC difference to the best model ({best}), paired bootstrap 95% interval:")
    print(diffs.round(4).to_string())

    if not show:
        plt.switch_backend("Agg")  # write files only, no windows
    figures = {
        "01_metric_comparison":  plot_metric_bars(table),
        "02_confusion_matrices": plot_confusion_matrices(results, y_test),
        "03_roc_curves":         plot_roc_curves(results, y_test),
        "04_pr_curves":          plot_pr_curves(results, y_test),
    }
    write_report(results, table, diffs, best, figures, out_dir, n_test=len(y_test))
    if show:
        plt.show()
    plt.close("all")
    return table


def parse_args(argv:list[str]|None=None) -> argparse.Namespace:
    """Read the command-line options for the model comparison (see the module docstring)."""
    p = argparse.ArgumentParser(description="Compare the saved models on the test set.")
    p.add_argument("--models", nargs="+", choices=list(cfg.MODEL_FILES), default=None,
                   help="models to compare (default: every saved model)")
    p.add_argument("--out-dir", default=cfg.COMPARISON_DIR, help="where to write the report")
    p.add_argument("--show", action="store_true", help="also open the figures in windows")
    return p.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    run_comparison(args.models, args.out_dir, args.show)
