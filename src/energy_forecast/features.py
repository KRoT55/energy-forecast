"""Calendar + lag features that are known at day-ahead forecast time."""
from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from . import config as cfg


def make(s: pd.Series) -> pd.DataFrame:
    idx = s.index
    hol = USFederalHolidayCalendar().holidays(idx.min(), idx.max())
    X = pd.DataFrame(index=idx)
    X["hour"] = idx.hour
    X["dow"] = idx.dayofweek
    X["month"] = idx.month
    X["doy"] = idx.dayofyear
    X["weekend"] = (idx.dayofweek >= 5).astype(int)
    X["holiday"] = idx.normalize().isin(hol).astype(int)
    X["doy_sin"] = np.sin(2 * np.pi * X["doy"] / 365.25)
    X["doy_cos"] = np.cos(2 * np.pi * X["doy"] / 365.25)
    for lag in cfg.LAGS:
        X[f"lag_{lag}h"] = s.shift(lag)
    # yesterday's level and peak, last week's level — all observed ≥ 24 h before the target
    X["mean_prev_day"] = s.shift(24).rolling(24).mean()
    X["max_prev_day"] = s.shift(24).rolling(24).max()
    X["mean_prev_week"] = s.shift(24).rolling(168).mean()
    return X


def split(X: pd.DataFrame, y: pd.Series):
    d = X.join(y).dropna()
    cols = list(X.columns)
    tr = d.loc[:cfg.TRAIN_END]
    va = d.loc[cfg.TRAIN_END:cfg.VALID_END].iloc[1:]
    te = d.loc[cfg.VALID_END:].iloc[1:]
    return (tr[cols], tr[y.name]), (va[cols], va[y.name]), (te[cols], te[y.name])
