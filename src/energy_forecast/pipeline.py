"""Entry point: python -m energy_forecast  -> model, metrics, figures, README results."""
from __future__ import annotations

import argparse
import json

from . import config as cfg
from . import data, features, model, viz


def update_readme(s: dict, table) -> None:
    readme = cfg.ROOT / "README.md"
    start, end = "<!-- results:start -->", "<!-- results:end -->"
    text = readme.read_text(encoding="utf-8") if readme.exists() else ""
    if start not in text:
        return
    rows = ["| Model | MAPE | MAE, MW | RMSE, MW |", "|---|---:|---:|---:|"]
    for name, r in table.sort_values("MAPE_%").iterrows():
        b = "**" if name == "XGBoost" else ""
        rows.append(f"| {b}{name}{b} | {b}{r['MAPE_%']:.2f}%{b} | {r['MAE_MW']:,.0f} | {r['RMSE_MW']:,.0f} |")
    block = "\n".join([start,
        f"*Test set: {s['test_hours']:,} unseen hours ({s['test_from']} → {s['test_to']}); "
        f"trained on {s['train_hours']:,} hours, early-stopped on 2016.*", "", *rows, "",
        f"XGBoost cuts the error of the best naive forecast by **{s['improvement_pct']:.0f}%**. "
        f"Worst hours: around {s['worst_hour']:02d}:00 (MAPE {s['worst_hour_mape']:.1f}%).", "",
        "![error comparison](reports/figures/compare.png)",
        "![error by hour](reports/figures/by_hour.png)",
        "![feature importance](reports/figures/importance.png)", end])
    a, b = text.index(start), text.index(end) + len(end)
    readme.write_text(text[:a] + block + text[b:], encoding="utf-8")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="energy_forecast")
    ap.add_argument("--no-gif", action="store_true")
    ap.add_argument("--no-readme", action="store_true")
    a = ap.parse_args(argv)

    s_load = data.load()
    X = features.make(s_load)
    train, valid, test = features.split(X, s_load)
    m = model.fit(train, valid)
    table, frame = model.evaluate(m, test)
    imp = model.importance(m, list(X.columns))

    by_hour = ((frame["XGBoost"] - frame["actual"]).abs() / frame["actual"] * 100
               ).groupby(frame.index.hour).mean()
    best_naive = table.drop("XGBoost")["MAPE_%"].min()
    s = {"train_hours": len(train[0]), "test_hours": len(test[0]),
         "test_from": str(test[0].index.min().date()), "test_to": str(test[0].index.max().date()),
         "best_iteration": int(m.best_iteration),
         "mape_xgb": round(table.loc["XGBoost", "MAPE_%"], 2),
         "mape_best_naive": round(best_naive, 2),
         "improvement_pct": round((1 - table.loc["XGBoost", "MAPE_%"] / best_naive) * 100, 1),
         "worst_hour": int(by_hour.idxmax()), "worst_hour_mape": round(float(by_hour.max()), 2),
         "top_feature": imp.index[-1]}

    f = cfg.FIGURES
    viz.cover_png(frame, s, f / "cover.png")
    if not a.no_gif:
        viz.cover_gif(frame, s, f / "cover.gif")
    viz.compare_png(table, s, f / "compare.png")
    viz.by_hour_png(frame, f / "by_hour.png")
    viz.importance_png(imp, f / "importance.png")
    table.round(3).to_csv(cfg.REPORTS / "metrics.csv")
    frame.round(1).to_csv(cfg.REPORTS / "test_predictions.csv")
    (cfg.REPORTS / "summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    if not a.no_readme:
        update_readme(s, table)
    print(table.round(2).to_string())
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
