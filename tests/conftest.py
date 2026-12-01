import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def raw():
    """Synthetic hourly load (tests only): daily + weekly + yearly cycles, noise,
    one duplicated DST hour and a 2-hour gap — the same quirks as the real file."""
    idx = pd.date_range("2014-01-01", "2017-12-31 23:00", freq="h")
    h, dow, doy = idx.hour, idx.dayofweek, idx.dayofyear
    rng = np.random.default_rng(0)
    load = (30000 + 6000 * np.sin(2 * np.pi * (h - 6) / 24) - 3000 * (dow >= 5)
            + 5000 * np.cos(2 * np.pi * (doy - 200) / 365.25) + rng.normal(0, 600, len(idx)))
    df = pd.DataFrame({"Datetime": idx.astype(str), "PJME_MW": load.round()})
    df = pd.concat([df, df.iloc[[100]]]).drop(index=[200, 201])     # dup + gap
    return df.sample(frac=1, random_state=0)                        # unsorted, like the raw file
