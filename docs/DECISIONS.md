# Decision log

## 001 — Day-ahead setting, lags ≥ 24 h only
- **Context:** most public notebooks on this dataset use lag-1 features and report ~1–2% MAPE.
- **Decision:** forecast tomorrow's 24 hours with data available today → minimum lag 24 h.
- **Why:** matches how grid operators actually use forecasts; prevents leakage. Covered by a test.

## 002 — Chronological train / validation / test
- train 2002–2015, validation 2016 (early stopping), test 2017-01 → 2018-08 (13 897 hours).

## 003 — XGBoost
- **Alternatives:** SARIMA (one seasonality, slow on 120k points), Prophet (weak on hourly multi-seasonality), LSTM (more data/compute, less interpretable).
- **Result:** MAPE 6.0% vs 7.3% (same hour yesterday) and 11.0% (same hour last week); early stopping at ~280 trees.

## 004 — No weather (for now)
- **Why:** keep v1 to one data source; quantify how far calendar + history go.
- **Consequence:** errors peak in the afternoon when temperature-driven AC load varies — next step in ISSUES.
