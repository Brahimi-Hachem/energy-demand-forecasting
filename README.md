# energy-demand-forecasting

[![CI](https://github.com/Brahimi-Hachem/energy-demand-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/Brahimi-Hachem/energy-demand-forecasting/actions)

Hourly electricity demand on the Belgian grid (2024): seasonal naive vs SARIMA vs LightGBM with lag and calendar features, compared with a 4-fold rolling-origin backtest.

## Problem
TODO(CEO): write the "why" paragraph: why hourly load forecasts matter, who uses them, and why this comparison.

The question: does a gradient-boosting model with lag features beat a classical SARIMA and a seasonal naive baseline on hourly demand, and is the gap stable across time?

## Data
- Source: Elia Transmission Belgium, Elia Open Data portal, dataset `ods001`, "Measured and forecasted total load on the Belgian grid (Historical data)". Used: measured total load, 15-minute values in MW, averaged to hours.
- Licence: Elia Open Data Licence. The licence page states the data are governed by Creative Commons Attribution 4.0 International (CC BY 4.0), Belgian law (https://opendata.elia.be/pages/licence/, checked 2026-12-03).
- Attribution: "Elia Transmission Belgium SA, Elia Open Data (ods001), CC BY 4.0".
- Date range: 2024-01-01 00:00 to 2024-12-31 23:00 UTC, 8,784 hours. 35,136 quarter-hour rows, no missing hours.
- Dataset link: https://opendata.elia.be/explore/dataset/ods001/

Raw data is not committed. Run `data/download_data.py` (see `data/README.md`). No account or API key is needed.

Why this source: the first choice, Open Power System Data, had no stated data licence; EIA (U.S.) returned HTTP 503 on every request on 2026-12-03, so it was dropped (see `data/README.md`).

## Approach
- **Setup.** Hourly series in UTC (15-minute data averaged to hours). Expanding training window. Four consecutive 28-day test blocks ending at the last hour of 2024. Forecast origins at 00:00 UTC every day; each origin forecasts the next 24 hours (day-ahead, CEO choice).
- **Seasonal naive.** `y(t) = y(t - 168 h)`, same hour one week earlier.
- **SARIMA.** `SARIMA(1,0,1)(1,1,1)[24]` on the last 672 hours before the test block. Parameters are estimated once per fold; each origin re-runs the Kalman filter over its own 672-hour window with those fixed parameters. Chosen for CPU runtime. Order not tuned.
- **LightGBM.** One direct model per fold (`horizon_step` is a feature). Features: demand at the same hour of the last known day, demand one and two weeks before the target hour, last observed value, mean of the last 24 h and last 168 h, hour, day of week, month, weekend flag. Trained on all origins whose whole 24-hour block ends before the test block starts. Hyperparameters fixed (400 rounds, learning rate 0.05, 31 leaves), not tuned.
- **Leakage rule.** Every feature for target `t` is built from positions before the forecast origin, or from the calendar. `tests/test_features.py` changes the future values and checks that the features do not move.
- **Metrics.** MAE (MW) and MAPE (%) per fold. Mean and sample standard deviation (ddof=1) across the four folds. LightGBM is also compared with each baseline fold by fold (relative MAE gain).

TODO(CEO): write the leakage-check explanation in your own words (how you checked it, what the test does and does not prove).

## Results
Numbers below come from `results.json` (run of `python -m energy_demand_forecasting.backtest`, 24 h day-ahead, 672 origin-hour forecasts per fold, 58 s on CPU).

Mean ± sample std over 4 folds, MAE in MW (MAPE in %):

| Model | MAE mean ± std | MAPE mean ± std |
|---|---|---|
| Seasonal naive (168 h) | 387.9 ± 131.8 | 4.11 ± 1.26 |
| SARIMA(1,0,1)(1,1,1)[24] | 499.9 ± 34.4 | 5.29 ± 0.34 |
| LightGBM (lag + calendar) | 327.4 ± 78.7 | 3.42 ± 0.73 |

Per fold MAE (MW):

| Fold | Test start (UTC) | Seasonal naive | SARIMA | LightGBM |
|---|---|---|---|---|
| 1 | 2024-09-11 | 225.4 | 457.3 | 241.6 |
| 2 | 2024-10-09 | 336.5 | 530.4 | 280.2 |
| 3 | 2024-11-06 | 504.2 | 525.0 | 402.9 |
| 4 | 2024-12-04 | 485.5 | 486.7 | 384.8 |

Paired, fold by fold:
- LightGBM vs SARIMA: LightGBM has lower MAE in 4 of 4 folds. Relative MAE gain 47.2%, 47.2%, 23.2%, 20.9% (mean 34.6%, std 14.5 points).
- LightGBM vs seasonal naive: lower MAE in 3 of 4 folds. Relative gain −7.2% (fold 1, worse), 16.7%, 20.1%, 20.8% (mean 12.6%, std 13.3 points).

TODO(CEO): interpret the fold-to-fold results. The hook question "is a 3% gain real?" is answered by the per-fold gains and their spread, not by one number.

Figure: `figures/forecast_fold4.png` (fold 4, day-ahead forecasts stitched over 28 days).

## How to run
```powershell
./tasks.ps1 setup
./tasks.ps1 test
.\.venv\Scripts\python data\download_data.py
.\.venv\Scripts\python -m energy_demand_forecasting.backtest
```
Runs on CPU only. Tested on this machine (Windows 11, Python 3.12). Tested on a clean clone: no (not yet).

## Project structure
```
src/energy_demand_forecasting/   package code (data, features, models, metrics, backtest)
data/download_data.py            Elia download script (raw data is git-ignored)
tests/                           pytest tests on synthetic series (no network, no real data)
figures/                         saved plots
results.json                     backtest output (per fold, summary, paired gains)
notebooks/                       exploration only
```

## Limits
- One region, one year, four test folds of 28 days. Folds are not independent; four numbers are a small sample for a standard deviation.
- Fold 1 shows seasonal naive beating LightGBM, so the LightGBM gain is not uniform across time.
- SARIMA parameters are not re-estimated inside a fold, and the order was not tuned. SARIMA is worse than seasonal naive here, which may reflect these choices; a refitted or tuned SARIMA could differ.
- LightGBM has no hyperparameter search; the test folds were not used for tuning.
- No weather, holiday, or price features.
- Elia data are measured and upscaled values as published; cleaning found no missing hours in 2024.

## Next steps
Tune both models with an inner validation split, add weather and holiday features, add prediction intervals, and test more horizons.

## Licence
Code: MIT (see LICENSE). Data: Elia Open Data Licence, CC BY 4.0 (see Data section).

## Built with AI assistance
Built with AI assistance for scaffolding and review; data choices, analysis and write-up are mine.
