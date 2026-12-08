"""
Project settings. Edit the values here, not in the modules that use them.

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
# --use-machine-id options and the random forest's grid search can try it; logistic
# regression and XGBoost leave it out unless asked.
LIST_CATEGORICAL_FEATURES: list = [
    "machine_id",
]

# ---------------------------------------------------------------------------
# Tuning, shared by every model (utils.tune_and_fit)
# ---------------------------------------------------------------------------
# Stage 1 picks hyperparameters by cross-validated TUNE_SCORING; stage 2 picks the decision
# threshold by cross-validated THRESHOLD_METRIC. Both use CV_FOLDS time-ordered folds on the
# training set only. Each train_*.py script can override these on its command line.
CV_FOLDS: int = 5
TUNE_SCORING: str = "average_precision"   # = PR AUC: ranking quality on the rare class
THRESHOLD_METRIC: str = "mcc"             # key of utils.THRESHOLD_SCORERS; "none" keeps 0.5
N_JOBS: int = -1                          # parallel CV fits (-1 = every core)
IMPORTANCE_REPEATS: int = 5               # shuffles per column for permutation importance

# ---------------------------------------------------------------------------
# Model settings (defaults of each train_*.py script's config class)
# ---------------------------------------------------------------------------
# "param_grid" is the stage 1 grid. Its keys use sklearn's step__parameter names. With
# tuning on (the default), the grid overrides the matching single values above it.

LOGISTIC_REGRESSION: dict = {
    "impute_strategy": "median",     # SimpleImputer strategy for missing temperatures
    # Off: data_pipeline already supplies temperature_missing, so this would duplicate it.
    "add_missing_indicator": False,
    "use_splines": True,             # False = plain scaled features
    "spline_n_knots": 20,            # more knots = more flexible curve per feature
    "spline_degree": 3,
    "C": 1.0,                        # inverse regularisation strength
    "class_weight": "balanced",      # only ~20% of rows need maintenance
    "max_iter": 2000,
    "param_grid": {
        "clf__C": [0.1, 1.0, 10.0],
        "preprocess__num__splines__n_knots": [10, 20],
    },
}

RANDOM_FOREST: dict = {
    "n_estimators": 200,
    "min_samples_leaf": 50,          # every leaf averages >= 50 rows: no memorising single rows
    "class_weight": "balanced",
    "use_machine_id": False,         # one-hot encode machine_id (only used with --no-tune)
    "n_jobs": 1,                     # CV fits run one at a time: each forest uses every core
    "param_grid": {
        "clf__min_samples_leaf": [1, 5, 20, 50],
        "use_machine_id": [False, True],   # train_randomforest.py turns this into the encoder step
    },
}

XGBOOST: dict = {
    # Single values, used with --no-tune. The tuned model uses the grid's best instead.
    "n_estimators": 200,
    "max_depth": 3,                  # shallow: the signal is per-feature thresholds
    "learning_rate": 0.05,
    "min_child_weight": 1.0,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "reg_lambda": 1.0,
    "balance_classes": True,         # scale_pos_weight = negatives / positives (~4)
    "xgb_n_jobs": 1,                 # threads per model; parallelism comes from the CV fits
    "param_grid": {
        "clf__max_depth": [1, 2, 3],
        "clf__learning_rate": [0.05, 0.1],
        "clf__n_estimators": [200, 400],
    },
}

# ---------------------------------------------------------------------------
# Saved models and reports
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
# Per-model report folders (display name -> folder), written by the *_report.py scripts.
# Figures go in <folder>/<prefix>_figures and numbers in <folder>/<prefix>_metrics.json.
REPORT_DIRS: dict = {
    "Logistic regression": ("docs/LogisticRegression", "logisticregression"),
    "Random forest":       ("docs/RandomForest", "randomforest"),
    "XGBoost":             ("docs/XGBoost", "xgboost"),
}
