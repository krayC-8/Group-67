"""
The objective of this is to import and clean the data.

Public entry points:
    load_train_test()   load + clean + split, returns X_train, X_test, y_train, y_test (used by train_*.py)
    load_file(), run_clean(), run_feature_label_split()   the individual steps, for notebooks/reports
    check_no_leakage()  guard against derived (leaky) columns being used as model inputs

Functions starting with "__" are internal cleaning steps called by run_clean().
All settings (file path, dtypes, expected ranges/categories, feature lists) come from config.py.

Follows the preprocessing recommended by the EDA (docs/EDA/EDA_Presentation.md, section 13):
dtypes -> drop leaky columns -> |vibration| -> keep outliers -> chronological split ->
missing-temperature indicator -> threshold flags. Missing temperatures are NOT imputed here:
imputation has to be fitted on the training rows only, so each model does it in its own
pipeline (median for logistic regression and random forest; XGBoost handles NaN natively).
Scaling and class weighting are also left to the model pipelines.
"""
# TODO LOWPRIO check if temperature values matches the moving average (no sudden drops, rise)

print(" Loading Data Cleaning functions...",)
import pandas as pd
import config as cfg  # settings (file path, dtypes, ranges, features...) live in config.py

# Derived columns other than the label. They are outputs of the same process as the label
# (together they reproduce it exactly, see the EDA), so using any of them as a model input
# is target leakage.
LEAKY_COLUMNS = frozenset(cfg.LIST_DERIVED_COLUMNS) - {cfg.LABEL_COLUMN}

def load_file(path:str) -> pd.DataFrame:
    """Read the raw CSV at `path` into a DataFrame, without any cleaning.

    Args:
        path: CSV path, relative to the working directory (normally cfg.FILEPATH, run
            from the repository root).

    Returns:
        The raw DataFrame.

    Raises:
        Whatever pandas raises (e.g. FileNotFoundError, pandas.errors.ParserError). The
        error is not caught: without the data there is nothing to run, so the program stops.
    """
    assert isinstance(path,str)
    try:
        return pd.read_csv(path)
    except Exception:
        print(f"Failed to load raw training data from {path!r}.")
        raise  # re-raise the original error so the program terminates with its traceback


def __dedupe(d:pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate rows. Currently a no-op: the EDA found no duplicates to remove.
    Kept as a placeholder so run_clean's steps stay in one place."""
    assert isinstance(d, pd.DataFrame)
    # No Action needed...
    pass
    return d

def __set_dtypes(d:pd.DataFrame,) -> pd.DataFrame:
    """Cast each column to the dtype given in cfg.MAP_DTYPES.

    "datetime" columns are parsed with cfg.MAP_DTYPE_TIMEFORMAT; every other dtype
    (e.g. "category", bool) goes through astype. Modifies `d` in place and
    returns it. Raises (KeyError/ValueError) if a column is missing or a value cannot be
    converted, which is deliberate: bad raw data should stop the pipeline.
    """
    assert isinstance(d, pd.DataFrame)
    for col, dtype in cfg.MAP_DTYPES.items():
        if "datetime" == dtype:
            d[col] = pd.to_datetime(d[col], format=cfg.MAP_DTYPE_TIMEFORMAT)
        else:
            d[col] = d[col].astype(dtype)
    return d

def __split_by_col(d:pd.DataFrame, *col:str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split `d` column-wise into (everything except `col`, only `col`).

    Args:
        d: DataFrame to split. It is not modified.
        *col: One or more column names to pull out. All must exist in `d`.

    Returns:
        (rest, selected): two DataFrames with the same row index. `selected` is a
        DataFrame even when only one column is given.
    """
    assert isinstance(d, pd.DataFrame)
    assert col, "At least one column name is required."
    cols = list(col)
    missing = set(cols).difference(d.columns)
    assert not missing, f"Columns not found: {sorted(missing)}"
    return d.drop(columns=cols), d[cols]

def __warn_numcol_ranges(d:pd.DataFrame, strict=False) -> None:
    """Check each numeric column in cfg.MAP_RANGES against its expected (min, max).

    Prints a warning for every column whose min or max falls outside the range, and a
    "severe" warning for a listed column that is not numeric. Nothing in `d` is changed;
    out-of-range values are only reported (fixing them is up to the other cleaning steps).

    Args:
        d: Cleaned DataFrame (dtypes already set).
        strict: If True, raise TypeError on the first non-numeric column, or ValueError
            at the end if any range warnings were printed. Default False only warns.
    """
    assert isinstance(d, pd.DataFrame)
    warnings = 0
    for col, minmax in cfg.MAP_RANGES.items():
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
                    print(f"Warning: Column {col} maximum value {s.max()} was positive. (Value expected to be negative only)")
                print(f"Warning: Column {col} maximum value {s.max()} exceeded expected maximum of {minmax[1]}")
                warnings += 1
        else:
            print(f"Severe Warning: Column {col} unexpected dtype {s.dtype} (expected float, int.)")
            if strict: raise TypeError
    if strict and warnings: raise ValueError 
    if warnings: print("Number of warnings (numeric columns):", int(warnings))
    return 

def __warn_catcol_categories(d:pd.DataFrame, strict=False) -> None:
    """Check each categorical column in cfg.MAP_CATEGORIES has exactly the expected categories.

    Prints a warning if a column has categories that are not expected, or is missing some
    that are, and a "severe" warning if a listed column is not of category dtype.
    Nothing in `d` is changed.

    Args:
        d: Cleaned DataFrame (dtypes already set, so these columns should be "category").
        strict: If True, raise TypeError on the first non-category column, or ValueError
            at the end if any category warnings were printed. Default False only warns.
    """
    assert isinstance(d, pd.DataFrame)
    warnings = 0
    for col, exp_st in cfg.MAP_CATEGORIES.items():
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

def __add_vibration_magnitude(d:pd.DataFrame) -> pd.DataFrame:
    """Add "vibration_magnitude" = |vibration|. Modifies `d` in place; raw "vibration" is kept.

    The EDA (section 9) found the negative readings are sign errors: their magnitudes and
    maintenance rates match the positive readings, and strongly negative readings trigger
    maintenance exactly like strongly positive ones. The magnitude is the model input; the
    raw signed column stays in the frame for reports only.
    """
    assert isinstance(d, pd.DataFrame)
    assert "vibration" in d.columns, "Expected a column 'vibration', not found."
    d["vibration_magnitude"] = d["vibration"].abs()
    return d

def __add_threshold_flags(d:pd.DataFrame) -> pd.DataFrame:
    """Add the engineered features from the EDA (section 11). Modifies `d` in place.

    - high_temperature_flag: temperature > cfg.HIGH_TEMPERATURE_THRESHOLD (90 C). Every
      reading above it needs maintenance; a linear model cannot learn that step by itself.
      A missing temperature gives 0 (NaN > 90 is False).
    - high_vibration_flag: vibration_magnitude > cfg.HIGH_VIBRATION_THRESHOLD (80 mm/s).
    - temperature_missing: 1 if the temperature reading is missing. Some missing readings
      hide high temperatures, so the fact that a value is missing is itself informative.

    Each flag uses only its own row, so computing them before the train/test split does not
    leak anything. Stored as 0/1 ints so they pass through the numeric model pipelines.
    Must run before any imputation, or temperature_missing would always be 0.
    """
    assert isinstance(d, pd.DataFrame)
    assert "vibration_magnitude" in d.columns, "Run __add_vibration_magnitude first."
    d["high_temperature_flag"] = (d["temperature"] > cfg.HIGH_TEMPERATURE_THRESHOLD).astype(int)
    d["high_vibration_flag"] = (d["vibration_magnitude"] > cfg.HIGH_VIBRATION_THRESHOLD).astype(int)
    d["temperature_missing"] = d["temperature"].isna().astype(int)
    return d

def run_clean(d:pd.DataFrame) -> pd.DataFrame:
    """Clean the raw data and add the engineered features.

    Steps, in order: dedupe -> set dtypes -> add vibration_magnitude -> add threshold flags and
    temperature_missing -> range and category checks (warnings only).

    Missing temperatures are left as NaN: imputing here, before the train/test split, would
    leak test rows into the imputed value. Each model imputes inside its own pipeline.
    Outliers are kept, as the EDA recommends (they are the most informative readings).

    Args:
        d: Raw DataFrame from load_file. It is modified in place as well as returned.

    Returns:
        The cleaned DataFrame, still containing the label and derived columns.
    """
    # functions are arranged in this way for easy development.
    # for fellow developers: ctrl-click to access the function. Feel free to make any changes you want.
    assert isinstance(d, pd.DataFrame)
    print(" Performing Data Cleaning..." )
    d = __dedupe(d)
    d = __set_dtypes(d)
    d = __add_vibration_magnitude(d)
    d = __add_threshold_flags(d)
    __warn_numcol_ranges(d)
    __warn_catcol_categories(d)
    print("Done")
    return d

def split_nonlabels_labels(d:pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split `d` into (all columns except the label, the label column cfg.LABEL_COLUMN).

    The first part still contains the derived (leaky) columns; use
    run_feature_label_split to get model-safe features.
    """
    assert isinstance(d, pd.DataFrame)
    return __split_by_col(d, cfg.LABEL_COLUMN)

def split_features_derived(d:pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split `d` into (candidate features, all derived columns in cfg.LIST_DERIVED_COLUMNS).

    The derived columns include the label itself, so the first part is free of both the
    label and the leaky columns.
    """
    assert isinstance(d, pd.DataFrame)
    return __split_by_col(d, *cfg.LIST_DERIVED_COLUMNS)

def run_feature_label_split(d:pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (features, labels) from a cleaned DataFrame.

    features: every column except the derived ones (so no label and no leaky columns).
        It may still hold columns that are not model inputs, e.g. timestamps or IDs;
        load_train_test picks the model columns from the feature lists in config.py.
    labels: a one-column DataFrame holding cfg.LABEL_COLUMN.
    """
    f, _ = split_features_derived(d)
    _, l = split_nonlabels_labels(d)
    return f, l

def check_no_leakage(features) -> None:
    """Refuse to train if a derived (leaky) column was configured as an input feature.

    Args:
        features: Iterable of column names the model will be trained on.

    Raises:
        ValueError: listing every name that is in LEAKY_COLUMNS.
    """
    leaked = LEAKY_COLUMNS.intersection(features)
    if leaked:
        raise ValueError(f"Target-leaking columns configured as features: {sorted(leaked)}")

def chronological_split(X:pd.DataFrame, y:pd.Series, timestamps:pd.Series,
                        test_size:float=cfg.TEST_SIZE) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split rows by time: the earliest (1 - test_size) for training, the latest test_size for testing.

    This matches real use (train on the past, predict the future) and keeps future readings
    out of training (EDA section 8). The original row index is kept, so the test rows can
    still be looked up in the cleaned frame with .loc[X_test.index].

    Returns:
        X_train, X_test, y_train, y_test, each in chronological order.
    """
    assert 0 < test_size < 1, "test_size must be a fraction between 0 and 1."
    order = timestamps.sort_values(kind="stable").index
    X, y = X.loc[order], y.loc[order]
    cut = int(round(len(X) * (1 - test_size)))
    return X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]

def load_train_test() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Clean the raw data, select the model features and return X_train, X_test, y_train, y_test.

    This is the single source of the train/test split: every train_*.py script calls it,
    so all models see the same rows. The split is chronological (see chronological_split);
    the test fraction is cfg.TEST_SIZE. Missing temperatures are still NaN, for the model
    pipelines to impute using the training rows only.

    Returns:
        X_train, X_test: DataFrames with cfg.LIST_NUMERIC_FEATURES + cfg.LIST_CATEGORICAL_FEATURES.
        y_train, y_test: Series of 0/1 ints (1 = maintenance required).
    """
    d = load_file(cfg.FILEPATH)
    d = run_clean(d)
    features, labels = run_feature_label_split(d)
    feature_cols = cfg.LIST_NUMERIC_FEATURES + cfg.LIST_CATEGORICAL_FEATURES
    check_no_leakage(feature_cols)
    X = features[feature_cols]
    # 0/1 ints rather than bools: XGBoost expects integer class labels.
    y = labels[cfg.LABEL_COLUMN].astype(int)
    return chronological_split(X, y, features[cfg.TIMESTAMP_COLUMN])

print("Done!")