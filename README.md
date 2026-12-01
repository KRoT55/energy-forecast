<p align="center"><img src="reports/figures/cover.gif" width="100%" alt="energy-forecast cover: actual vs forecast load in the peak week"></p>

# energy-forecast

> Forecast hourly electricity demand **a day ahead** for the eastern PJM grid (US Mid-Atlantic)
> and prove it beats the forecasts a grid operator gets for free.

![python](https://img.shields.io/badge/python-3.10+-0aac23?style=flat-square&labelColor=07110a) ![tests](https://img.shields.io/badge/tests-5_passing-0aac23?style=flat-square&labelColor=07110a) ![model](https://img.shields.io/badge/XGBoost-day--ahead-0aac23?style=flat-square&labelColor=07110a) ![portfolio](https://img.shields.io/badge/%3EK55-portfolio-39ff88?style=flat-square&labelColor=07110a)

**Part of:** [KRoT55 portfolio](https://github.com/KRoT55) · **Known issues:** [ISSUES.md](ISSUES.md)

---

## 🎯 Goal
Grid operators commit power plants a day in advance. Every percent of forecast error is either
expensive reserve capacity or a risk of shortage. The question: how much better than "tomorrow looks
like today" can a model get using only the load history and the calendar?

## 🧩 Task
- **Input:** hourly load of PJM East, 2002–2018 (145k hours).
- **Output:** a forecast for every hour of the next day, made with information available the day before.
- **Success metric:** MAPE on 19 months of never-seen data, compared with two naive baselines
  (same hour yesterday, same hour last week).

## 📦 Data
| Source | Rows | Period | Notes |
|---|---|---|---|
| PJM East hourly load ([PJM Data Miner](https://dataminer2.pjm.com/), via the widely used [Kaggle "Hourly Energy Consumption"](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption) extract; [GitHub copy](https://github.com/Leon0200/PJME_Hourly)) | 145 366 | 2002-01 → 2018-08 | MW, local time |

Cleaning: the file is unsorted; daylight-saving fall-back creates duplicate timestamps (averaged);
30 missing hours (spring-forward and outages) are time-interpolated, at most 3 in a row.

## 🛠 Implementation
```
raw csv ─► regular hourly series ─► features known 24 h ahead ─► chronological split
                                     calendar · holidays          train 2002–2015
                                     lags 24/48/72/168/336 h      valid 2016 (early stopping)
                                     yesterday mean/max, week mean test  2017-01 → 2018-08
                                                   │
                         XGBoost  vs  same-hour-yesterday  vs  same-hour-last-week
                                                   │
                          metrics · error by hour · importance · pstyle charts
```

## 🤔 Why this way
| Decision | Alternatives | Why |
|---|---|---|
| Only lags ≥ 24 h | lag 1 h (much easier) | a day-ahead forecast can't see the last 23 hours; using them inflates accuracy — a classic leak. Tested in `test_features_have_no_leakage` |
| Chronological split, separate validation year | random K-fold | random splits put future hours in training; early stopping on 2016 keeps the test set clean |
| XGBoost on tabular features | ARIMA/SARIMA, Prophet, LSTM | handles several seasonalities and holidays without manual differencing, trains in seconds, strong baseline in load-forecasting competitions |
| Naive baselines in every report | model metrics alone | "6% MAPE" means nothing without "what does doing nothing give?" |
| MAPE + MAE + RMSE | one metric | MAPE for readability, MW errors for operational cost, RMSE to see big misses |

Full log: [docs/DECISIONS.md](docs/DECISIONS.md).

## 📊 Results
Filled in automatically by `python -m energy_forecast`:

<!-- results:start -->
*Test set: 13,897 unseen hours (2017-01-01 → 2018-08-03); trained on 122,375 hours, early-stopped on 2016.*

| Model | MAPE | MAE, MW | RMSE, MW |
|---|---:|---:|---:|
| **XGBoost** | **6.03%** | 1,904 | 2,544 |
| Same hour yesterday | 7.32% | 2,300 | 3,134 |
| Same hour last week | 10.99% | 3,511 | 4,794 |

XGBoost cuts the error of the best naive forecast by **18%**. Worst hours: around 16:00 (MAPE 6.8%).

![error comparison](reports/figures/compare.png)
![error by hour](reports/figures/by_hour.png)
![feature importance](reports/figures/importance.png)
<!-- results:end -->

## 🚀 Run it
```bash
git clone https://github.com/KRoT55/energy-forecast && cd energy-forecast
python -m venv .venv && .venv\Scripts\activate     # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python -m energy_forecast       # ~2 min incl. animated cover; --no-gif for ~15 s
pytest -q
```

## 🔭 Next steps
- **Add temperature.** Weather drives most of the remaining error (see the afternoon peak in the
  error-by-hour chart). ERA5 hourly temperature for Philadelphia/Baltimore/Washington via Open-Meteo.
- Prediction intervals (quantile objective) — operators plan reserves on P90, not on the mean.
- Backtest by month to show the error in heat waves and cold snaps separately.

## 💡 What I learned
- The honest version of a forecast (no information newer than 24 h) is much harder than tutorials suggest.
- Yesterday's load explains half of the model; calendar effects and weekly patterns add the rest.
- Without weather, gains over naive are real but limited (~18%) — knowing *why* is part of the result.

---
<sub>Charts styled with [pstyle](https://github.com/KRoT55/pstyle) · built by <a href="https://github.com/KRoT55">KRoT55</a></sub>
