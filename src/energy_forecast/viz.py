"""All project charts through pstyle (KRoT55 Terminal style)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

import pstyle
from pstyle import palette as P

PROJECT = "energy-forecast"
SRC = "PJM East hourly load 2002–2018 · test set 2017-01 → 2018-08"
STYLES = {"Actual": {"color": P.INK, "lw": 1.6},
          "XGBoost": {"color": P.SERIES[0], "lw": 2.4},
          "Same hour yesterday": {"color": P.SERIES[1], "lw": 1.6, "ls": (0, (3, 2))}}


def pick_week(frame: pd.DataFrame) -> pd.DataFrame:
    """The test week with the highest peak load (the hardest, most interesting week)."""
    peak_day = frame["actual"].idxmax().normalize()
    start = peak_day - pd.Timedelta(days=peak_day.dayofweek)
    return frame.loc[start:start + pd.Timedelta(hours=167)]


def _week_ticks(ax, wk):
    ticks = np.arange(0, len(wk), 24)
    ax.set_xticks(ticks, [wk.index[i].strftime("%a %d %b") for i in ticks])
    ax.set_ylabel("GW")


def _kpis(s):
    return [(f"{s['mape_xgb']:.1f}%", "MAPE"), (f"-{s['improvement_pct']:.0f}%", "error vs naive")]


def cover_png(frame, s, path: Path) -> Path:
    wk = pick_week(frame) / 1000
    fig, ax = pstyle.figure("Day-ahead load forecast", f"PJM East · peak week {wk.index[0]:%d %b %Y} · GW",
                            source=SRC, project=PROJECT, kpis=_kpis(s),
                            command="python -m energy_forecast --plot peak-week")
    x = np.arange(len(wk))
    for name, col in [("Actual", "actual"), ("Same hour yesterday", "Same hour yesterday"),
                      ("XGBoost", "XGBoost")]:
        ax.plot(x, wk[col], label=name, **STYLES[name])
    ax.set_xlim(0, len(x) + 28)
    pstyle.glow(ax, ax.get_lines()[2:])
    pstyle.label_ends(ax, fmt="{:.0f}")
    _week_ticks(ax, wk)
    pstyle.save(fig, path)
    return path


def cover_gif(frame, s, path: Path) -> Path:
    wk = pick_week(frame) / 1000
    x = np.arange(len(wk))
    pstyle.animate_lines(
        x, {"Actual": wk["actual"].to_numpy(), "XGBoost": wk["XGBoost"].to_numpy(),
            "Same hour yesterday": wk["Same hour yesterday"].to_numpy()},
        "Day-ahead load forecast", f"PJM East · peak week {wk.index[0]:%d %b %Y} · GW",
        source=SRC, project=PROJECT, kpis=_kpis(s), path=path, fmt="{:.0f}",
        styles=STYLES, setup=lambda ax: _week_ticks(ax, wk),
        command="python -m energy_forecast --plot peak-week", draw_seconds=3.0, fps=12)
    return path


def compare_png(table: pd.DataFrame, s, path: Path) -> Path:
    fig, ax = pstyle.figure("Error on unseen data", "mean absolute % error, 19 months of hourly test data",
                            source=SRC, project=PROJECT, kpis=_kpis(s),
                            command="python -m energy_forecast --evaluate")
    order = table["MAPE_%"].sort_values(ascending=False)
    pstyle.bars(ax, [n.replace("Same hour ", "") for n in order.index], order.round(1).tolist(),
                fmt="{:g}%")
    ax.set_ylabel("MAPE, %")
    pstyle.save(fig, path)
    return path


def by_hour_png(frame, path: Path) -> Path:
    err = lambda c: (frame[c] - frame["actual"]).abs() / frame["actual"] * 100
    h = pd.DataFrame({"XGBoost": err("XGBoost"), "Same hour yesterday": err("Same hour yesterday")})
    h = h.groupby(frame.index.hour).mean()
    fig, ax = pstyle.figure("Where the error lives", "MAPE by hour of day, test set",
                            source=SRC, project=PROJECT, command="python -m energy_forecast --by hour")
    for c in ["XGBoost", "Same hour yesterday"]:
        ax.plot(h.index, h[c], label=c, marker="o", ms=4, **{k: v for k, v in STYLES[c].items() if k != "lw"})
    ax.set_xlim(0, 23 + 6)
    pstyle.glow(ax)
    pstyle.label_ends(ax, fmt="{:.1f}%")
    ax.set_xticks(range(0, 24, 3), [f"{i:02d}:00" for i in range(0, 24, 3)])
    ax.set_ylabel("MAPE, %")
    pstyle.save(fig, path)
    return path


def importance_png(imp: pd.Series, path: Path) -> Path:
    imp = (imp / imp.sum() * 100).tail(10)
    fig, ax = pstyle.figure("What the model looks at", "share of total gain, top 10 features",
                            source=SRC, project=PROJECT, command="python -m energy_forecast --importance",
                            rect=pstyle.plot_rect(left=0.09, right=0.04, bottom=0.03))
    vmax = imp.max() * 1.15
    seg = vmax / 26
    for i, v in enumerate(imp):
        k = 0
        while k < v / seg:
            w = seg * 0.74 * min(1, v / seg - k)
            ax.add_patch(Rectangle((k * seg, i - 0.3), w, 0.6, color=P.SERIES[0],
                                   alpha=0.55 + 0.45 * k * seg / vmax, zorder=3))
            k += 1
        ax.text(v + vmax * 0.015, i, f"{v:.0f}%", va="center", fontsize=10, color=P.INK,
                fontweight="bold", family=P.FONT)
    ax.set_yticks(range(len(imp)), imp.index)
    ax.set_ylim(-0.6, len(imp) - 0.4)
    ax.set_xlim(0, vmax * 1.1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("% of gain")
    pstyle.save(fig, path)
    return path
