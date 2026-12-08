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
RANDOM_STATE: int = 67
TEST_SIZE: float = 0.2          # fraction of rows held out for the test set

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

# Expected (min, max) of numeric columns. Values outside the range only print a warning.
MAP_RANGES: dict = {
    "vibration":                (0, 114),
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

# Columns used by the models. Anything not listed here (e.g. timestamp) is dropped.
LIST_NUMERIC_FEATURES: list = [
    "temperature",
    "vibration",
    "humidity",
    "pressure",
    "energy_consumption",
]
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
