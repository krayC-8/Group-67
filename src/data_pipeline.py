"""
The objective of this is to import and clean the data. 
"""
# TODO add docstrings for all functions, ideally when all is finalized. 
# TODO deal with the vibration issue
# TODO LOWPRIO check if temperature values matches the moving average (no sudden drops, rise)

print(" Loading Data Cleaning functions...",)
import pandas as pd
import numpy as np

from utils import RANDOM_STATE, TEST_SIZE
from sklearn.model_selection import train_test_split

FILEPATH:str  = r"data/proj_machine_readings.csv"
MAP_DTYPES:dict = {
    "timestamp":            "datetime",
    "machine_id":           "category",
    "machine_status":       "category",
    "failure_type":         "category",
    "anomaly_flag":         bool,
    "maintenance_required": bool,
}
MAP_DTYPE_TIMEFORMAT = "%Y-%m-%d %H:%M:%S"
MAP_RANGES:dict = {  # minmax
    "vibration":                (0,114), 
    "humidity":                 (30,80),
    "pressure":                 (1,5),
    "energy_consumption":	    (0.5,5),
    "predicted_remaining_life": (1,499),
}
MAP_CATEGORIES:dict = {
    "machine_status":   {0,1,2},
    "failure_type":     {"Normal", "Vibration Issue", "Overheating", "Pressure Drop", "Electrical Fault"},
    "machine_id":       set(range(1,51)),
}
# List of derived columns. 
# These should not be fed into the model as they contain the answer.
LIST_DERIVED_COLUMNS = [
    "machine_status",
    "anomaly_flag",
    "predicted_remaining_life",
    "failure_type",
    "downtime_risk",
    "maintenance_required"
]
LABEL_COLUMN:str = "maintenance_required"
# Derived columns other than the label. They are outputs of the same process as the label
# (together they reproduce it exactly, see the EDA), so using any of them as a model input
# is target leakage.
LEAKY_COLUMNS = frozenset(LIST_DERIVED_COLUMNS) - {LABEL_COLUMN}
# Columns used by the models. Anything not listed here (e.g. timestamp) is dropped.
LIST_NUMERIC_FEATURES = [
    "temperature",
    "vibration",
    "humidity",
    "pressure",
    "energy_consumption",
]

LIST_CATEGORICAL_FEATURES = [
    "machine_id",
]

def load_file(path:str) -> pd.DataFrame:
    assert isinstance(path,str)
    try:
        d = pd.read_csv(path)
        return d
    except Exception as e:
        print("Failed to load raw training data.", e)
    


def __dedupe(d:pd.DataFrame) -> pd.DataFrame:
    assert isinstance(d, pd.DataFrame)
    # No Action needed...
    pass
    return d

def __set_dtypes(d:pd.DataFrame,) -> pd.DataFrame:
    assert isinstance(d, pd.DataFrame)
    for col, dtype in MAP_DTYPES.items():
        if "datetime" == dtype:
            d[col] = pd.to_datetime(d[col], format=MAP_DTYPE_TIMEFORMAT)
        else:
            d[col] = d[col].astype(dtype)
    return d

def __split_by_col(d:pd.DataFrame, *col:str) -> tuple[pd.DataFrame, pd.DataFrame]:
    assert isinstance(d, pd.DataFrame)
    assert col, "At least one column name is required."
    cols = list(col)
    missing = set(cols).difference(d.columns)
    assert not missing, f"Columns not found: {sorted(missing)}"
    return d.drop(columns=cols), d[cols]

def __warn_numcol_ranges(d:pd.DataFrame, strict=False) -> None:
    assert isinstance(d, pd.DataFrame)
    warnings = 0
    for col, minmax in MAP_RANGES.items():
        minmax:tuple[int,int]
        s = d[col]
        # check if the column is the correct dtype
        from pandas.api.types import is_integer_dtype, is_float_dtype
        if is_integer_dtype(s) or is_float_dtype(s):
            # check range
            # if min is too small
            if s.min() < minmax[0]:
                # if value expected to be positive
                if minmax[0] == 0:
                    print(f"Warning: Column {col} minimum value {s.min()} was negative. (Value expected to be positive only)")
                print(f"Warning: Column {col} minimum value {s.min()} was below expected minimum of {minmax[0]}")
                warnings += 1
            # if max is too large
            if s.max() > minmax[1]:
                # if value expected to be negative
                if minmax[1] == 0:
                    print(f"Warning: Column {col} minimum value {s.max()} was positive. (Value expected to be negative only)")
                print(f"Warning: Column {col} maximum value {s.max()} exceeded expected maximum of {minmax[1]}")
                warnings += 1
        else:
            print(f"Severe Warning: Column {col} unexpected dtype {s.dtype} (expected float, int.)")
            if strict: raise TypeError
    if strict and warnings: raise ValueError 
    if warnings: print("Number of warnings (numeric columns):", int(warnings))
    return 

def __warn_catcol_categories(d:pd.DataFrame, strict=False) -> None:
    assert isinstance(d, pd.DataFrame)
    warnings = 0
    for col, exp_st in MAP_CATEGORIES.items():
        exp_st:set
        s = d[col]
        # check if the column is the correct dtype...
        if s.dtype.name == "category":
            col_st = set(s.cat.categories.to_list())
            # check if value has all the categories.
            if exp_st == col_st: continue
            if not exp_st.issuperset(col_st):
                # Write the differences.
                print(f"Warning: Column {col} contains unexpected categories {tuple(col_st.difference(exp_st))}")
                warnings += 1
            else: 
                print(f"Warning: Column {col} does not have categories {tuple(exp_st.difference(col_st))}")
                warnings += 1
        else:
            print(f"Severe Warning: Column {col} unexpected dtype {s.dtype} (expected category)")
            if strict: raise TypeError
    if strict and warnings: raise ValueError 
    if warnings: print("Number of warnings (categorical columns):", int(warnings))
    return 

def __impute_col_temp(d:pd.DataFrame, colname:str="temperature") -> pd.DataFrame:
    # Perform mean imputation TODO use a better one if we can justify it
    # ?can we use ffill (fill next null with previous valid number)?? 

    # we use mean here because the number of outliers are not significant enough.
    assert isinstance(d,pd.DataFrame)
    d[colname] = d[colname].fillna(d[colname].mean())
    return d

def __fix_vib_negative_value(d:pd.DataFrame) -> pd.DataFrame:
    assert isinstance(d, pd.DataFrame)
    assert "vibration" in d.columns, "Expected a column 'vibration', not found."
    # Assume the negative values are just reported wrongly; as negative values.
    # so the solution would be to convert it back to positive values.
    d["vibration"] = d["vibration"].abs()

    return d

def run_clean(d:pd.DataFrame, impute:bool=True) -> pd.DataFrame:
    """Clean the raw data. With impute=False, missing temperatures are left as NaN
    so a model pipeline can impute them after the train/test split (no leakage)."""
    # functions are arranged in this way for easy development.
    # for fellow developers: ctrl-click to access the function. Feel free to make any changes you want.
    assert isinstance(d, pd.DataFrame)
    print(" Performing Data Cleaning..." )
    d = __dedupe(d)
    d = __set_dtypes(d)
    d = __fix_vib_negative_value(d)
    __warn_numcol_ranges(d)
    __warn_catcol_categories(d)
    if impute:
        d = __impute_col_temp(d)  # FIXME MOVE THIS TO AFTER SPLITTING STEP (DATA LEAKAGE)
    print("Done")
    return d

def split_nonlabels_labels(d:pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    assert isinstance(d, pd.DataFrame)
    return __split_by_col(d, LABEL_COLUMN)

def split_features_derived(d:pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    assert isinstance(d, pd.DataFrame)
    return __split_by_col(d, *LIST_DERIVED_COLUMNS)

def run_feature_label_split(d:pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    f, _ = split_features_derived(d)
    _, l = split_nonlabels_labels(d)
    return f, l

def check_no_leakage(features) -> None:
    """Refuse to train if a derived (leaky) column was configured as an input feature."""
    leaked = LEAKY_COLUMNS.intersection(features)
    if leaked:
        raise ValueError(f"Target-leaking columns configured as features: {sorted(leaked)}")

def load_train_test(impute:bool=True) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Clean the raw data, select the model features and return X_train, X_test, y_train, y_test.

    impute=False keeps missing values as NaN, for models that impute inside their own pipeline.
    """
    d = load_file(FILEPATH)
    d = run_clean(d, impute=impute)
    features, labels = run_feature_label_split(d)
    X = features[LIST_NUMERIC_FEATURES + LIST_CATEGORICAL_FEATURES]
    # 0/1 ints rather than bools: XGBoost expects integer class labels.
    y = labels[LABEL_COLUMN].astype(int)

    # stratify keeps the same maintenance/no-maintenance ratio in train and test.
    return train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

print("Done!")