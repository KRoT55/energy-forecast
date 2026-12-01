# energy-forecast — issues

| # | Status | Problem | Next action |
|---|---|---|---|
| 1 | open | No weather features → gain over naive only ~18%; error peaks ~16:00 (AC load). | Add hourly ERA5 temperature (Open-Meteo archive) for 3 big PJM East cities; expect a big MAPE drop. Needs network on the PC (Claude's sandbox can't reach Open-Meteo). |
| 2 | open | Data is a 2018 Kaggle extract via a GitHub copy, not PJM's live API. | Optional: pull 2019–2025 from PJM Data Miner (free account) to show the model on recent years. |
| 3 | open | Point forecast only. | Quantile objective → P10/P90 band on the cover chart. |
| 4 | open | Animated cover is 3.3 MB (168 points, 12 fps). | Fine for GitHub (<10 MB); shrink with fewer frames if pages load slowly. |
| 5 | open | No dashboard (CLI + README only). | Optional Streamlit page: pick a date → forecast vs actual. |
| 6 | done | Overlapping end-of-line labels on close lines. | pstyle `label_ends` now nudges labels apart. |
