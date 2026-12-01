import numpy as np
import pandas as pd

from energy_forecast import config, data, features, model


def test_clean_regular_hourly_index(raw):
    s = data.clean(raw)
    assert s.index.is_monotonic_increasing and s.index.is_unique
    assert (s.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all()
    assert s.isna().sum() == 0


def test_features_have_no_leakage(raw):
    s = data.clean(raw)
    X = features.make(s)
    lag_cols = [c for c in X.columns if c.startswith("lag_")]
    assert min(int(c[4:-1]) for c in lag_cols) >= 24          # day-ahead: nothing newer than 24 h
    t = s.index[500]
    assert X.loc[t, "lag_24h"] == s.loc[t - pd.Timedelta(hours=24)]
    assert X.loc[t, "mean_prev_day"] == s.loc[t - pd.Timedelta(hours=47):t - pd.Timedelta(hours=24)].mean()


def test_split_is_chronological(raw, monkeypatch):
    monkeypatch.setattr(config, "TRAIN_END", "2015-12-31 23:00")
    monkeypatch.setattr(config, "VALID_END", "2016-12-31 23:00")
    s = data.clean(raw)
    (Xtr, _), (Xva, _), (Xte, _) = features.split(features.make(s), s)
    assert Xtr.index.max() < Xva.index.min() and Xva.index.max() < Xte.index.min()


def test_model_beats_naive(raw):
    s = data.clean(raw)
    tr, va, te = features.split(features.make(s), s)
    m = model.fit(tr, va, n_estimators=300)
    table, frame = model.evaluate(m, te)
    assert table.loc["XGBoost", "MAPE_%"] < table.loc["Same hour yesterday", "MAPE_%"]
    assert set(frame.columns) >= {"actual", "XGBoost"}


def test_metrics_known_values():
    y = pd.Series([100.0, 200.0])
    m = model.metrics(y, pd.Series([110.0, 180.0]))
    assert np.isclose(m["MAPE_%"], 10.0) and np.isclose(m["MAE_MW"], 15.0)
