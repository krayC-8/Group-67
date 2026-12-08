"""
Generate the figures and numbers behind docs/RandomForest/RandomForest_Presentation.md.

The model is trained exactly as in train_randomforest.py (same split, same grid, same folds,
decision threshold tuned by cross-validated MCC). The grid search is run here to plot the
cross-validated score of every setting in config.RANDOM_FOREST["param_grid"]; the final model
is then fitted with the grid's best setting, as train_randomforest.py does.

Outputs (folders from config.REPORT_DIRS):
    docs/RandomForest/randomforest_figures/*.png    figures
    docs/RandomForest/randomforest_metrics.json     every number quoted in the presentation

Usage (from the repository root):
    python src/randomforest_report.py
"""

from dataclasses import replace

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

import config as cfg
import data_pipeline
import evaluate
import report_plots as rp
import train_randomforest as trf
import utils as u

NAME = trf.NAME
# Leaf size of the leakage-demonstration forest. Kept small on purpose: with the leaky columns
# the forest needs no smoothing to reach a perfect score.
LEAKY_DEMO_LEAF_SIZE = 5


def impurity_importance(model: Pipeline) -> pd.Series:
    """Mean decrease in impurity per input column; the 50 machine_id one-hot columns are summed."""
    names = model.named_steps["preprocess"].get_feature_names_out()
    imp = pd.Series(model.named_steps["clf"].feature_importances_, index=names)
    imp.index = ["machine_id" if n.startswith("cat__machine_id") else n.split("__", 1)[1] for n in imp.index]
    imp = imp.groupby(level=0).sum()
    return imp / imp.sum()


def main() -> None:
    """Run every section of the random forest report and write its figures and metrics."""
    _, fig_dir, metrics_path = rp.start_report(NAME)
    metrics: dict = {}

    pipe = data_pipeline.DataPipeline()   # one load + clean, shared by every section below
    X_train, X_test, y_train, y_test = pipe.split
    config = trf.RFConfig()
    cv = u.make_cv(config.cv_folds)   # the same time-ordered folds as train_randomforest.py
    metrics["data"] = rp.data_summary(X_train, X_test, y_test, config.numeric_features)

    # ---------------------------------------------------------------- 1. hyperparameter grid
    # The grid train_randomforest.py searches (min_samples_leaf x machine_id), scored by CV
    # PR-AUC on the training set. Same folds, so the best setting here is the one it picks.
    print("Grid search (min_samples_leaf x machine_id) ...")
    search = GridSearchCV(
        trf.build_randomforest_model(config), trf.sklearn_param_grid(config),
        scoring=config.tune_scoring, cv=cv, n_jobs=config.n_jobs,
    ).fit(X_train, y_train)
    grid = pd.DataFrame(search.cv_results_)
    grid = pd.DataFrame({
        "min_samples_leaf": grid["param_clf__min_samples_leaf"].astype(int),
        "machine_id": grid["param_preprocess__cat"].map(lambda v: "excluded" if v == "drop" else "included"),
        "cv_pr_auc": grid["mean_test_score"],
        "cv_std": grid["std_test_score"],
    }).sort_values("cv_pr_auc", ascending=False)
    used = grid.iloc[0]   # the setting the grid search chooses
    metrics["grid"] = grid.to_dict(orient="records")
    metrics["used_setting_cv_pr_auc"] = float(used.cv_pr_auc)
    metrics["best_setting"] = used.to_dict()

    rp.plot_cv_grid(
        grid.assign(setting="machine_id " + grid.machine_id), x="min_samples_leaf", hue="setting",
        reference=used.cv_pr_auc,
        reference_label=f"Chosen (leaf={used.min_samples_leaf}, machine_id {used.machine_id}) ({used.cv_pr_auc:.3f})",
        ylim=(grid.cv_pr_auc.min() - 0.02, grid.cv_pr_auc.max() + 0.01),
        title=f"Cross-validated PR-AUC by Forest Setting (training set, {cv.n_splits} time-ordered folds)",
        xlabel="min_samples_leaf", fig_dir=fig_dir,
    )

    # ---------------------------------------------------------------- 2. final model
    # The grid's best setting, fitted on all training rows, then threshold tuning: what
    # train_randomforest.py produces, without repeating the grid search.
    print("Final model (best setting + threshold tuning) ...")
    final_config = replace(config, tune=False, min_samples_leaf=int(used.min_samples_leaf),
                           use_machine_id=used.machine_id == "included")
    model = trf.fit_model(final_config, X_train, y_train)
    section, pred = rp.final_model_section(model, X_test, y_test, NAME, fig_dir)
    metrics.update(section)

    # ---------------------------------------------------------------- 3. feature importance
    imp = impurity_importance(u.find_pipeline(model))
    perm = evaluate.report_permutation_importance(
        model, X_test, y_test, scoring=config.tune_scoring,
        n_repeats=config.importance_repeats, random_state=config.random_state,
    )
    metrics["impurity_importance"] = imp.sort_values(ascending=False).to_dict()
    metrics["permutation_importance"] = perm["perm_mean"].to_dict()
    rp.plot_importance_pair(imp, "Impurity Importance (share of total, machine_id summed)",
                            "Share of impurity decrease", perm, fig_dir)

    effects = rp.plot_feature_effects(model, X_train, config.numeric_features, fig_dir)
    metrics["feature_effect_range"] = rp.effect_ranges(effects)

    # ---------------------------------------------------------------- 4. error analysis
    metrics.update(rp.recall_by_case(pipe.test_rows(), y_test, pred, fig_dir))

    # ---------------------------------------------------------------- 5. why the leakage guard exists
    leak_model = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(n_estimators=config.n_estimators, min_samples_leaf=LEAKY_DEMO_LEAF_SIZE,
                                       class_weight=config.class_weight, n_jobs=-1,
                                       random_state=config.random_state)),
    ])
    metrics["leaky_model"] = rp.leaky_model_scores(
        leak_model, rp.leaky_frame(pipe.cleaned, cfg.LIST_NUMERIC_FEATURES), pipe.split)

    rp.write_metrics(metrics, metrics_path)


if __name__ == "__main__":
    main()
