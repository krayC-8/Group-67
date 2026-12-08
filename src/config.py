"""
Project settings. Edit the values here, not in the modules that use them.

Every constant in the project lives here, not only the ones shared between modules.
Settings that belong to one model carry that model's prefix: LOGREG_, RF_ or XGB_.
(Exceptions: utils.THRESHOLD_SCORERS, which holds sklearn scorer objects, and plot styling.)

Keep this file to plain values (no functions, no logic) so it stays as easy to edit as a
JSON/TOML file. Import it as:

    import config as cfg
    cfg.RANDOM_STATE

(`cfg`, not `config`: the training scripts already use `config` for their model settings.)
"""

# ---------------------------------------------------------------------------
# Reproducibility and train/test split
# ---------------------------------------------------------------------------
RANDOM_STATE: int = 67          # seeds the models and the bootstrap (the split and CV folds are chronological)
TEST_SIZE: float = 0.2          # fraction of rows held out for the test set: the latest 20% by timestamp

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
# Resamples of the test set for the bootstrap confidence intervals in evaluate.py.
BOOTSTRAP_SAMPLES: int = 1000

# Business cost of each error, for `--threshold-metric cost` and the cost column in the
# model comparison. Only the ratio matters. ASSUMPTION, to be confirmed with the plant: a
# missed failure (breakdown, unplanned downtime) costs 10x an unneeded inspection.
COST_MISSED_FAILURE: float = 10.0   # false negative
COST_FALSE_ALARM: float = 1.0       # false positive: one unneeded inspection

# ---------------------------------------------------------------------------
# Raw data
# ---------------------------------------------------------------------------
FILEPATH: str = r"data/proj_machine_readings.csv"   # relative to the repository root

# Column dtypes applied when cleaning. "datetime" is parsed with MAP_DTYPE_TIMEFORMAT;
# anything else is passed to pandas .astype().
MAP_DTYPES: dict = {
    "timestamp":            "datetime",
    "machine_id":           "category",
    "machine_status":       "category",
    "failure_type":         "category",
    "anomaly_flag":         bool,
    "maintenance_required": bool,
}
MAP_DTYPE_TIMEFORMAT: str = "%Y-%m-%d %H:%M:%S"
TIMESTAMP_COLUMN: str = "timestamp"   # used to order rows for the chronological train/test split

# Expected (min, max) of numeric columns. Values outside the range only print a warning.
# Raw vibration is signed (negative values are sign errors, see the EDA); its magnitude is not.
MAP_RANGES: dict = {
    "temperature":              (35, 122),
    "vibration":                (-114, 114),
    "vibration_magnitude":      (0, 114),
    "humidity":                 (30, 80),
    "pressure":                 (1, 5),
    "energy_consumption":       (0.5, 5),
    "predicted_remaining_life": (1, 499),
}

# Expected categories of categorical columns. Missing or extra categories print a warning.
MAP_CATEGORIES: dict = {
    "machine_status":   {0, 1, 2},
    "failure_type":     {"Normal", "Vibration Issue", "Overheating", "Pressure Drop", "Electrical Fault"},
    "machine_id":       set(range(1, 51)),
}

# ---------------------------------------------------------------------------
# Label and features
# ---------------------------------------------------------------------------
LABEL_COLUMN: str = "maintenance_required"

# Derived columns. These should not be fed into the model as they contain the answer
# (together they reproduce the label exactly, see the EDA): using any of them as a model
# input is target leakage. data_pipeline.check_no_leakage() enforces this.
LIST_DERIVED_COLUMNS: list = [
    "machine_status",
    "anomaly_flag",
    "predicted_remaining_life",
    "failure_type",
    "downtime_risk",
    "maintenance_required",
]

# Engineered threshold features (EDA sections 6 and 9): every reading above either threshold
# needs maintenance. data_pipeline adds high_temperature_flag and high_vibration_flag from these.
HIGH_TEMPERATURE_THRESHOLD: float = 90.0   # degrees C
HIGH_VIBRATION_THRESHOLD: float = 80.0     # mm/s, applied to |vibration|

# Columns used by the models: the five features selected by the EDA (section 12). Anything not
# listed here is dropped. Excluded on purpose: humidity, pressure, energy_consumption (no
# signal), raw vibration (replaced by its magnitude), timestamp (only used for the split).
LIST_NUMERIC_FEATURES: list = [
    "temperature",
    "vibration_magnitude",
    "high_temperature_flag",
    "high_vibration_flag",
    "temperature_missing",
]
# machine_id has no signal either (EDA section 12, p = 0.24). It is still loaded so the
# --use-machine-id options and the report checks can try it, but no model uses it by default.
LIST_CATEGORICAL_FEATURES: list = [
    "machine_id",
]

# ---------------------------------------------------------------------------
# Saved models and the model comparison report
# ---------------------------------------------------------------------------
# Every train_*.py script saves its fitted model here (joblib), so evaluate.py can
# compare the models without retraining them. Paths are relative to the repository root.
MODEL_DIR: str = "saved_model"
MODEL_FILES: dict = {   # display name -> file inside MODEL_DIR
    "Logistic regression": "logistic_regression.joblib",
    "Random forest":       "random_forest.joblib",
    "XGBoost":             "xgboost.joblib",
}
COMPARISON_DIR: str = "docs/Model_Comparison"   # tables and figures written by evaluate.py

# Probability cut-off used when a model's decision threshold is not tuned. The reports also
# show every model's scores at this cut-off, next to the tuned one.
DEFAULT_THRESHOLD: float = 0.5

# ---------------------------------------------------------------------------
# Logistic regression (train_logisticregression.py, logisticregression_report.py)
# ---------------------------------------------------------------------------
# These are the defaults of train_logisticregression.LogRegConfig; command-line options
# override some of them for a single run.
LOGREG_IMPUTE_STRATEGY: str = "median"     # SimpleImputer strategy for missing numeric values
# Off: data_pipeline already supplies temperature_missing, so this would duplicate it.
LOGREG_ADD_MISSING_INDICATOR: bool = False
LOGREG_USE_SPLINES: bool = True            # False = plain scaled features (the original model)
LOGREG_SPLINE_N_KNOTS: int = 20            # more knots = more flexible curve per feature
LOGREG_SPLINE_DEGREE: int = 3
# "constant": values outside the training range get the edge value, instead of the curve
# shooting off to +/- infinity.
LOGREG_SPLINE_EXTRAPOLATION: str = "constant"
LOGREG_C: float = 1.0                      # inverse regularisation strength
LOGREG_CLASS_WEIGHT: str | None = "balanced"   # only ~20% of rows need maintenance
LOGREG_MAX_ITER: int = 2000

# Tuning, by cross-validation on the training set only.
LOGREG_TUNE: bool = True
LOGREG_PARAM_GRID: dict = {
    "clf__C": [0.1, 1.0, 10.0],
    "preprocess__num__splines__n_knots": [10, 20],
}
LOGREG_TUNE_SCORING: str = "average_precision"   # = PR AUC: ranking quality on the rare class
LOGREG_THRESHOLD_METRIC: str | None = "mcc"      # key of utils.THRESHOLD_SCORERS; None keeps DEFAULT_THRESHOLD
LOGREG_CV_FOLDS: int = 5
LOGREG_N_JOBS: int = -1                          # parallel CV fits (-1 = all cores)

LOGREG_FIGURE_DIR: str = "docs/LogisticRegression/logisticregression_figures"
LOGREG_METRICS_FILE: str = "docs/LogisticRegression/logisticregression_metrics.json"

# ---------------------------------------------------------------------------
# Random forest (train_randomforest.py, randomforest_report.py)
# ---------------------------------------------------------------------------
RF_IMPUTE_STRATEGY: str = "median"   # as the EDA recommends: as accurate as the mean (MAE 8.09), robust to outliers
RF_N_ESTIMATORS: int = 200
# Leaf size used with --no-tune. With tuning (the default) the grid below chooses it.
RF_MIN_SAMPLES_LEAF: int = 50        # stops trees memorising single rows
RF_CLASS_WEIGHT: str | None = "balanced"   # only ~20% of rows need maintenance
RF_N_JOBS: int = -1                  # threads per forest (-1 = all cores)
RF_CV_N_JOBS: int = 1                # parallel CV fits: 1, as the forest itself already uses every core

# Tuning, by time-ordered cross-validation on the training set only. The grid tries every
# leaf size below, each with and without machine_id (train_randomforest.PARAM_GRID). Small
# leaves memorise single rows; large ones smooth the forest and keep the saved model small
# (it reached ~80 MB at leaf size 5).
RF_TUNE: bool = True
RF_GRID_MIN_SAMPLES_LEAF: list = [1, 5, 20, 50]
RF_THRESHOLD_METRIC: str | None = "mcc"   # key of utils.THRESHOLD_SCORERS; None keeps DEFAULT_THRESHOLD
RF_CV_FOLDS: int = 5
RF_TUNE_SCORING: str = "average_precision"   # = PR AUC, for the grid search and permutation importance

# randomforest_report.py only: leaf size of the leakage demo model. Still the old value 5, not
# RF_MIN_SAMPLES_LEAF; set it to 50 and rerun the report to make the demo match the real model.
RF_REPORT_LEAK_MIN_SAMPLES_LEAF: int = 5

RF_FIGURE_DIR: str = "docs/RandomForest/randomforest_figures"
RF_METRICS_FILE: str = "docs/RandomForest/randomforest_metrics.json"

# ---------------------------------------------------------------------------
# XGBoost (train_xgboost.py, xgboost_report.py)
# ---------------------------------------------------------------------------
# These are the defaults of train_xgboost.XGBConfig; command-line options override some of
# them for a single run. With tuning on, XGB_PARAM_GRID overrides the matching values.
XGB_N_ESTIMATORS: int = 200
XGB_MAX_DEPTH: int = 3               # shallow: the signal is per-feature thresholds
XGB_LEARNING_RATE: float = 0.05
XGB_MIN_CHILD_WEIGHT: float = 1.0
XGB_SUBSAMPLE: float = 1.0
XGB_COLSAMPLE_BYTREE: float = 1.0
XGB_REG_LAMBDA: float = 1.0
XGB_BALANCE_CLASSES: bool = True     # scale_pos_weight = negatives / positives (~4)
XGB_EVAL_METRIC: str = "aucpr"
XGB_THREADS: int = 1                 # threads per model; parallelism comes from the CV (XGB_N_JOBS)

# Tuning, by cross-validation on the training set only.
XGB_TUNE: bool = True
XGB_PARAM_GRID: dict = {
    "clf__max_depth": [1, 2, 3],
    "clf__learning_rate": [0.05, 0.1],
    "clf__n_estimators": [200, 400],
}
XGB_TUNE_SCORING: str = "average_precision"   # = PR AUC
XGB_THRESHOLD_METRIC: str | None = "mcc"      # key of utils.THRESHOLD_SCORERS; None keeps DEFAULT_THRESHOLD
XGB_CV_FOLDS: int = 5
XGB_N_JOBS: int = -1                          # parallel CV fits (-1 = all cores)
XGB_IMPORTANCE_REPEATS: int = 5               # shuffles per feature for permutation importance

# xgboost_report.py only: tree depth of the reference bar in the grid figure (the old default).
XGB_REPORT_REFERENCE_DEPTH: int = 6

XGB_FIGURE_DIR: str = "docs/XGBoost/xgboost_figures"
XGB_METRICS_FILE: str = "docs/XGBoost/xgboost_metrics.json"
