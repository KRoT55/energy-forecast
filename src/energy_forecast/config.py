from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
FIGURES = ROOT / "reports" / "figures"
REPORTS = ROOT / "reports"
RAW_FILE = DATA_RAW / "PJME_hourly.csv"
SOURCE_URL = "https://raw.githubusercontent.com/Leon0200/PJME_Hourly/main/PJME_hourly.csv"
SOURCE_NAME = "PJM East hourly load 2002–2018"

TRAIN_END = "2015-12-31 23:00"      # train: 2002–2015
VALID_END = "2016-12-31 23:00"      # validation (early stopping): 2016
# test: 2017-01-01 → end of data (Aug 2018), never seen during training

LAGS = [24, 48, 72, 168, 336]       # only lags ≥ 24 h: known at forecast time (day-ahead)
SEED = 42

for p in (DATA_RAW, FIGURES):
    p.mkdir(parents=True, exist_ok=True)
