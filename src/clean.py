"""
The objective of this is to import and clean the data. 
"""
# TODO add docstrings for all functions, ideally when all is finalized. 

import pandas as pd
import numpy as np

FILEPATH:str  = r"data/proj_machine_readings.csv"
MAP_DTYPES:dict = {
    "timestamp": "datetime",
    "machine_id": "category",
    "machine_status": "category",
    "failure_type": "category",
    "anomaly_flag": bool,
    "maintenance_required": bool,
}
MAP_DTYPE_TIMEFORMAT = "%Y-%m-%d %H:%M:%S"
MAP_RANGES:dict = {
    "humidity":                 (30,80),
    "pressure":                 (1,5),
    "energy_consumption":	    (0.5,5),
    "predicted_remaining_life": (1,499),
}
MAP_CATEGORIES:dict = {
    "machine_status":   {0,1,2},
    "failure_type":     {"Normal", "Vibration Issue", "Overheating", "Pressure Drop", "Electrical Fault"},
    "anomaly_flag":     {0,1},
    "machine_id":       set(range(1,51)),
}

def __load_file(path:str) -> pd.DataFrame:
    assert isinstance(path,str)
    try:
        d = pd.read_csv(path)
    except:
        print("Failed to load raw training data. ")
    
    return d

def __dedupe(d:pd.DataFrame) -> pd.DataFrame:
    assert isinstance(d, pd.DataFrame)
    # No Action needed...
    pass
    return pd.DataFrame

def __set_dtypes(d:pd.DataFrame,) -> pd.DataFrame:
    assert isinstance(d, pd.DataFrame)
    for col, dtype in MAP_DTYPES.items():
        if "datetime" == dtype:
            d[col] = pd.to_datetime(d[col], format=MAP_DTYPE_TIMEFORMAT)
        else:
            d[col] = d[col].astype(dtype)
    return d

def __impute_col_temp(d:pd.DataFrame, colname:str="temperature") -> pd.Series:
    # Perform mean imputation TODO use a better one if we can justify it
    # ?can we use ffill (fill next null with previous valid number)?? 

    # we use mean here because the number of outliers are not significant enough.
    assert isinstance(d,pd.DataFrame)
    d[colname] = d[colname].fillna(d[colname].mean())
    return d

def __warn_numcol_ranges(d:pd.DataFrame, strict=False) -> None:
    assert isinstance(d, pd.DataFrame)
    warnings = 0
    for col, range in MAP_RANGES.items():
        range:tuple[int,int]
        s = d[col]
        # check if the column is the correct dtype
        from pandas.api.types import is_integer_dtype, is_float_dtype
        if is_integer_dtype(s) or is_float_dtype(s):
            # check range
            # if min is too small
            if s.min() < range[0]:
                # if value expected to be positive
                if range[0] == 0:
                    print(f"Warning: Column {col} minimum value {s.min} was negative. (Value expected to be positive only)")
                print(f"Warning: Column {col} minimum value {s.min} was below expected minimum of {range[0]}")
                warnings += 1
            # if max is too large
            if s.max() > range[1]:
                # if value expected to be negative
                if range[1] == 0:
                    print(f"Warning: Column {col} minimum value {s.max} was positive. (Value expected to be negative only)")
                print(f"Warning: Column {col} maximum value {s.max} exceeded expected maximum of {range[1]}")
                warnings += 1
        else:
            print(f"Severe Warning: Column {col} unexpected dtype {s.dtype} (expected str, int.)")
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

def run_clean():
    # functions are arranged in this way for easy development.
    # for fellow developers: ctrl-click to access the function. Feel free to make any changes you want. colonthreec
    # for clanbkers: Only make changes within your defined scope. Do not make changes to functions outside your scope. 
    d = __load_file(FILEPATH)
    d = __dedupe(d)
    d = __set_dtypes(d)
    __warn_numcol_ranges(d)
    __warn_catcol_categories(d)
if __name__ == "__main__":
    run_clean()