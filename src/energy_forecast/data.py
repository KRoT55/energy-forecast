"""Load the hourly series: sorted, de-duplicated, gaps filled on a regular grid."""
from __future__ import annotations

import pandas as pd
import requests

from . import config as cfg


def download(force: bool = False) -> None:
    if cfg.RAW_FILE.exists() and not force:
        return
    r = requests.get(cfg.SOURCE_URL, timeout=120)
    r.raise_for_status()
    cfg.RAW_FILE.write_bytes(r.content)


def clean(raw: pd.DataFrame) -> pd.Series:
    """Hourly MW series on a complete hourly index.
    DST fall-back produces duplicate timestamps (averaged); spring-forward and a few
    outages leave gaps (time-interpolated, at most 3 h in a row)."""
    s = (raw.assign(Datetime=pd.to_datetime(raw["Datetime"]))
            .groupby("Datetime")["PJME_MW"].mean().sort_index())
    full = pd.date_range(s.index.min(), s.index.max(), freq="h")
    s = s.reindex(full).interpolate(method="time", limit=3)
    s.index.name = "ts"
    s.name = "load_mw"
    return s.dropna()


def load() -> pd.Series:
    download()
    return clean(pd.read_csv(cfg.RAW_FILE))
