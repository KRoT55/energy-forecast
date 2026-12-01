"""XGBoost model, naive baselines and metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb

from . import config as cfg


def fit(train, valid, n_estimators: int = 3000) -> xgb.XGBRegressor:
    (Xtr, ytr), (Xva, yva) = train, valid
    m = xgb.XGBRegressor(n_estimators=n_estimators, learning_rate=0.03, max_depth=7,
                         subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                         early_stopping_rounds=100, random_state=cfg.SEED, n_jobs=-1)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    return m


def metrics(y: pd.Series, p: pd.Series) -> dict:
    e = p - y
    return {"MAPE_%": float(np.mean(np.abs(e) / y) * 100), "MAE_MW": float(np.mean(np.abs(e))),
            "RMSE_MW": float(np.sqrt(np.mean(e ** 2))), "bias_MW": float(e.mean())}


def baselines(X: pd.DataFrame) -> dict[str, pd.Series]:
    return {"Same hour yesterday": X["lag_24h"], "Same hour last week": X["lag_168h"]}


def evaluate(model, test) -> tuple[pd.DataFrame, pd.DataFrame]:
    Xte, yte = test
    preds = {"XGBoost": pd.Series(model.predict(Xte), index=Xte.index), **baselines(Xte)}
    table = pd.DataFrame({k: metrics(yte, v) for k, v in preds.items()}).T
    frame = pd.DataFrame({"actual": yte, **preds})
    return table, frame


def importance(model, cols) -> pd.Series:
    g = model.get_booster().get_score(importance_type="gain")
    return pd.Series({c: g.get(c, 0.0) for c in cols}).sort_values()
