"""
Generate the figures and numbers behind docs/RandomForest/RandomForest_Presentation.md.

The model is trained exactly as in train_randomforest.py (same split, same settings, default
0.5 threshold). Two checks are added for the report only, without changing the saved model:
a cross-validated sweep of min_samples_leaf with and without machine_id, and the threshold
that cross-validated MCC tuning would pick.

Outputs:
    docs/RandomForest/randomforest_figures/*.png    figures
    docs/RandomForest/randomforest_metrics.json     every number quoted in the presentation

Usage (from the repository root):
    python src/randomforest_report.py
"""

import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, TunedThresholdClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

import config as cfg
import data_pipeline
import evaluate
import report_plots as rp
import train_randomforest as trf
import utils as u
from evaluate import scores_at

OUT_DIR = "docs/RandomForest"
FIG_DIR = os.path.join(OUT_DIR, "randomforest_figures")
NAME = "Random forest"
CV_FOLDS = 5
SCORING = "average_precision"  # = PR AUC, the same tuning metric as the other two models


def impurity_importance(model: Pipeline) -> pd.Series:
    """Mean decrease in impurity per input column; the 50 machine_id one-hot columns are summed."""
    names = model.named_steps["preprocess"].get_feature_names_out()
    imp = pd.Series(model.named_steps["clf"].feature_importances_, index=names)
    imp.index = ["machine_id" if n.startswith("cat__machine_id") else n.split("__", 1)[1] for n in imp.index]
    imp = imp.groupby(level=0).sum()
    return imp / imp.sum()


def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    sns.set_theme(style="whitegrid")
    metrics: dict = {}

    X_train, X_test, y_train, y_test = data_pipeline.load_train_test(impute=False)
    features = cfg.LIST_NUMERIC_FEATURES + cfg.LIST_CATEGORICAL_FEATURES
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=cfg.RANDOM_STATE)
    metrics["data"] = rp.data_summary(X_train, X_test, y_test, features)

    # ---------------------------------------------------------------- 1. settings check
    # train_randomforest.py uses fixed settings (min_samples_leaf=5, machine_id included).
    # This sweep checks them by CV PR-AUC on the training set; it does not change the model.
    print("Settings check (min_samples_leaf x machine_id) ...")
    search = GridSearchCV(
        trf.build_randomforest_model(),
        {"clf__min_samples_leaf": [1, 5, 20, 50],
         "preprocess__cat": ["drop", OneHotEncoder(handle_unknown="ignore")]},   # machine_id off / on
        scoring=SCORING, cv=cv, n_jobs=1,   # the forest itself already uses every core
    ).fit(X_train, y_train)
    grid = pd.DataFrame(search.cv_results_)
    grid = pd.DataFrame({
        "min_samples_leaf": grid["param_clf__min_samples_leaf"].astype(int),
        "machine_id": grid["param_preprocess__cat"].map(lambda v: "excluded" if v == "drop" else "included"),
        "cv_pr_auc": grid["mean_test_score"],
        "cv_std": grid["std_test_score"],
    }).sort_values("cv_pr_auc", ascending=False)
    used = grid[(grid.min_samples_leaf == 5) & (grid.machine_id == "included")].iloc[0]
    metrics["grid"] = grid.to_dict(orient="records")
    metrics["used_setting_cv_pr_auc"] = float(used.cv_pr_auc)
    metrics["best_setting"] = grid.iloc[0].to_dict()

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=grid.assign(setting="machine_id " + grid.machine_id),
                x="min_samples_leaf", y="cv_pr_auc", hue="setting", ax=ax)
    ax.axhline(used.cv_pr_auc, color="red", linestyle="--",
               label=f"Setting used (leaf=5, machine_id included) ({used.cv_pr_auc:.3f})")
    ax.set_ylim(grid.cv_pr_auc.min() - 0.02, grid.cv_pr_auc.max() + 0.01)
    ax.set_title("Cross-validated PR-AUC by Forest Setting (training set, 5 folds)")
    ax.set_xlabel("min_samples_leaf")
    ax.set_ylabel("CV PR-AUC")
    ax.legend(fontsize=8, loc="lower right")
    rp.save(fig, FIG_DIR, "01_settings_check_cv_pr_auc")

    # ---------------------------------------------------------------- 2. final model (as trained)
    print("Final model (as in train_randomforest.py) ...")
    model = trf.build_randomforest_model().fit(X_train, y_train)
    threshold = 0.5
    proba = model.predict_proba(X_test)[:, 1]
    pred = model.predict(X_test)

    test = evaluate.evaluate(model, X_test, y_test, name=NAME)
    metrics["test"] = {k: float(v) for k, v in test.items() if k != "model"}
    metrics["at_default_threshold"] = scores_at(y_test, proba, threshold)

    # What CV-tuned MCC thresholding (as used for the other two models) would choose
    print("Threshold check (CV MCC, report only) ...")
    tuned = TunedThresholdClassifierCV(
        clone(model), scoring=u.THRESHOLD_SCORERS["mcc"], cv=cv, n_jobs=1,
    ).fit(X_train, y_train)
    cv_threshold = float(tuned.best_threshold_)
    metrics["cv_mcc_threshold"] = cv_threshold
    metrics["cv_mcc_at_threshold"] = float(tuned.best_score_)
    metrics["at_cv_mcc_threshold"] = scores_at(y_test, proba, cv_threshold)

    metrics["confusion_matrix"] = rp.plot_confusion_matrix(y_test, pred, threshold, FIG_DIR)
    rp.plot_pr_curve(y_test, proba, threshold, metrics["test"]["pr_auc"], NAME, FIG_DIR,
                     threshold_label="Threshold used")
    rp.plot_roc_curve(y_test, proba, metrics["test"]["roc_auc"], NAME, FIG_DIR)
    rp.plot_threshold_tradeoff(y_test, proba, FIG_DIR, [(cv_threshold, "CV-MCC tuned (not used)")])
    rp.plot_probability_distribution(y_test, proba, threshold, FIG_DIR, threshold_label="Threshold used")

    # ---------------------------------------------------------------- 3. feature importance
    imp = impurity_importance(model)
    perm = evaluate.report_permutation_importance(
        model, X_test, y_test, scoring=SCORING, random_state=cfg.RANDOM_STATE,
    )
    metrics["impurity_importance"] = imp.sort_values(ascending=False).to_dict()
    metrics["permutation_importance"] = perm["perm_mean"].to_dict()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    g = imp.sort_values(ascending=False)
    sns.barplot(x=g.values, y=g.index, ax=axes[0])
    axes[0].set_title("Impurity Importance (share of total, machine_id summed)")
    axes[0].set_xlabel("Share of impurity decrease")
    rp.plot_permutation_importance(perm, axes[1])
    rp.save(fig, FIG_DIR, "07_feature_importance")

    effects = rp.plot_feature_effects(model, X_train, cfg.LIST_NUMERIC_FEATURES, FIG_DIR)
    metrics["feature_effect_range"] = {
        col: {"min_avg_proba": min(e["avg_proba"]), "max_avg_proba": max(e["avg_proba"])}
        for col, e in effects.items()
    }

    # ---------------------------------------------------------------- 4. error analysis
    metrics.update(rp.recall_by_case(X_test, y_test, pred, FIG_DIR))

    # ---------------------------------------------------------------- 5. why the leakage guard exists
    leaky = rp.leaky_frame(cfg.LIST_NUMERIC_FEATURES)
    leak_model = Pipeline([
        ("impute", SimpleImputer(strategy="mean")),
        ("clf", RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced",
                                       n_jobs=-1, random_state=cfg.RANDOM_STATE)),
    ])
    leak_model.fit(leaky.loc[X_train.index], y_train)
    leak_proba = leak_model.predict_proba(leaky.loc[X_test.index])[:, 1]
    metrics["leaky_model"] = {
        "pr_auc": average_precision_score(y_test, leak_proba),
        "roc_auc": roc_auc_score(y_test, leak_proba),
        **scores_at(y_test, leak_proba, 0.5),
    }

    rp.write_metrics(metrics, os.path.join(OUT_DIR, "randomforest_metrics.json"))


if __name__ == "__main__":
    main()
