"""
Generate the figures and numbers behind docs/RandomForest/RandomForest_Presentation.md.

The model is trained exactly as in train_randomforest.py (same split, same grid, same folds,
decision threshold tuned by cross-validated MCC). The grid search is repeated here only to plot
the cross-validated score of every setting in train_randomforest.PARAM_GRID.

Outputs:
    docs/RandomForest/randomforest_figures/*.png    figures (cfg.RF_FIGURE_DIR)
    docs/RandomForest/randomforest_metrics.json     every number quoted in the presentation (cfg.RF_METRICS_FILE)

Usage (from the repository root):
    python src/randomforest_report.py
"""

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

FIG_DIR = cfg.RF_FIGURE_DIR
NAME = "Random forest"


def impurity_importance(model: Pipeline) -> pd.Series:
    """Mean decrease in impurity per input column; the 50 machine_id one-hot columns are summed."""
    names = model.named_steps["preprocess"].get_feature_names_out()
    imp = pd.Series(model.named_steps["clf"].feature_importances_, index=names)
    imp.index = ["machine_id" if n.startswith("cat__machine_id") else n.split("__", 1)[1] for n in imp.index]
    imp = imp.groupby(level=0).sum()
    return imp / imp.sum()


def main() -> None:
    """Run every section of the random forest report and write its figures and metrics."""
    rp.start_report(FIG_DIR)
    metrics: dict = {}

    pipe = data_pipeline.DataPipeline()   # one load + clean, shared by every section below
    X_train, X_test, y_train, y_test = pipe.split
    features = cfg.LIST_NUMERIC_FEATURES   # machine_id is loaded but dropped by default (see train_randomforest.py)
    cv = u.make_cv(cfg.RF_CV_FOLDS)   # the same time-ordered folds as train_randomforest.py
    metrics["data"] = rp.data_summary(X_train, X_test, y_test, features)

    # ---------------------------------------------------------------- 1. hyperparameter grid
    # The grid train_randomforest.py searches (min_samples_leaf x machine_id), scored by CV
    # PR-AUC on the training set. Same folds, so the best setting here is the one it picks.
    print("Grid search (min_samples_leaf x machine_id) ...")
    search = GridSearchCV(
        trf.build_randomforest_model(), trf.PARAM_GRID,
        scoring=cfg.RF_TUNE_SCORING, cv=cv, n_jobs=cfg.RF_CV_N_JOBS,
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
        xlabel="min_samples_leaf", fig_dir=FIG_DIR,
    )

    # ---------------------------------------------------------------- 2. final model (as trained)
    print("Final model (as in train_randomforest.py: threshold tuned by CV MCC) ...")
    model = trf.fit_model(X_train, y_train)
    section, pred = rp.final_model_section(model, X_test, y_test, NAME, FIG_DIR)
    metrics.update(section)

    # ---------------------------------------------------------------- 3. feature importance
    imp = impurity_importance(u.find_pipeline(model))
    perm = evaluate.report_permutation_importance(
        model, X_test, y_test, scoring=cfg.RF_TUNE_SCORING, random_state=cfg.RANDOM_STATE,
    )
    metrics["impurity_importance"] = imp.sort_values(ascending=False).to_dict()
    metrics["permutation_importance"] = perm["perm_mean"].to_dict()

    rp.plot_importance_pair(imp, "Impurity Importance (share of total, machine_id summed)",
                            "Share of impurity decrease", perm, FIG_DIR)

    effects = rp.plot_feature_effects(model, X_train, cfg.LIST_NUMERIC_FEATURES, FIG_DIR)
    metrics["feature_effect_range"] = rp.effect_ranges(effects)

    # ---------------------------------------------------------------- 4. error analysis
    metrics.update(rp.recall_by_case(pipe.test_rows(), y_test, pred, FIG_DIR))

    # ---------------------------------------------------------------- 5. why the leakage guard exists
    leak_model = Pipeline([
        ("impute", SimpleImputer(strategy=cfg.RF_IMPUTE_STRATEGY)),
        ("clf", RandomForestClassifier(n_estimators=cfg.RF_N_ESTIMATORS,
                                       min_samples_leaf=cfg.RF_REPORT_LEAK_MIN_SAMPLES_LEAF,
                                       class_weight=cfg.RF_CLASS_WEIGHT, n_jobs=cfg.RF_N_JOBS,
                                       random_state=cfg.RANDOM_STATE)),
    ])
    metrics["leaky_model"] = rp.leaky_model_scores(
        leak_model, rp.leaky_frame(pipe.cleaned, cfg.LIST_NUMERIC_FEATURES), pipe.split)

    rp.write_metrics(metrics, cfg.RF_METRICS_FILE)


if __name__ == "__main__":
    main()
