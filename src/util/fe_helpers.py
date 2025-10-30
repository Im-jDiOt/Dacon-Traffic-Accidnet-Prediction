import pandas as pd
import numpy as np

def convert_age(val):
    if pd.isna(val): return np.nan
    try:
        base = int(str(val)[:-1])
        return base if str(val)[-1] == "a" else base + 5
    except:
        return np.nan

def split_testdate(val):
    try:
        v = int(val)
        return v // 100, v % 100
    except:
        return np.nan, np.nan
    
def seq_cnt(series, target):
    return series.fillna("").apply(
        lambda x: str(x).split(",").count(target) if x else np.nan
    )

def seq_rate(series, target="1", trial=0):
    return series.fillna("").apply(
        lambda x: str(x).split(",").count(target) / (trial if trial != 0 else len(x.split(","))) if x else np.nan
    )

def seq_mean(series):
    return series.fillna("").apply(
        lambda x: np.fromstring(x, sep=",").mean() if x else np.nan
    )

def seq_std(series):
    return series.fillna("").apply(
        lambda x: np.fromstring(x, sep=",").std() if x else np.nan
    )