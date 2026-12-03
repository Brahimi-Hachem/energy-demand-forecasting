"""Rolling-origin backtest: seasonal naive vs SARIMA vs LightGBM.

Design
- Expanding training window. ``N_FOLDS`` consecutive test blocks of ``FOLD_DAYS``
  days end at the last hour of the series. Fold k trains only on data before its
  test block.
- Forecast origins: 00:00 UTC every day in the test block. At each origin a model
  forecasts the next ``HORIZON_HOURS`` hours using only data before the origin.
- SARIMA: parameters are estimated once per fold on the last ``SARIMA_WINDOW_HOURS``
  before the test block. Each origin re-runs the Kalman filter over its own window
  with those fixed parameters (no re-estimation inside a fold).
- LightGBM: one direct model per fold, trained on origins whose whole forecast
  block ends before the test block starts.
- Metrics: MAE (MWh) and MAPE (%) per fold, then mean and sample std over folds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .data import load_demand_csv  # noqa: E402
from .features import build_table  # noqa: E402
from .metrics import mae, mape, mean_std  # noqa: E402
from .models import (  # noqa: E402
    LGBM_PARAMS,
    lgbm_fit,
    lgbm_predict,
    sarima_fit,
    sarima_forecast,
    seasonal_naive,
)

# 24h day-ahead (CEO choice).
HORIZON_HOURS = 24
SEASON_HOURS = 168
SARIMA_ORDER = (1, 0, 1)
SARIMA_SEASONAL_ORDER = (1, 1, 1, 24)
SARIMA_WINDOW_HOURS = 672  # 4 weeks of history per SARIMA fit
N_FOLDS = 4
FOLD_DAYS = 28
MIN_HISTORY_HOURS = 336
MODELS = ("seasonal_naive", "sarima", "lightgbm")


def fold_test_starts(index: pd.DatetimeIndex, n_folds: int, fold_days: int) -> list[pd.Timestamp]:
    end_excl = index[-1] + pd.Timedelta(hours=1)
    starts = [end_excl - pd.Timedelta(days=fold_days * (n_folds - k)) for k in range(n_folds)]
    if starts[0] < index[0] + pd.Timedelta(hours=MIN_HISTORY_HOURS) + pd.Timedelta(days=1):
        raise ValueError("series too short for the requested folds")
    return starts


def run_fold(
    y: pd.Series, test_start: pd.Timestamp, fold_days: int, horizon: int
) -> tuple[dict, pd.DataFrame]:
    vals = y.to_numpy(dtype=float)
    test_end = test_start + pd.Timedelta(days=fold_days)
    test_origins = pd.date_range(test_start, test_end - pd.Timedelta(days=1), freq="D", tz="UTC")
    train_last_origin = test_start - pd.Timedelta(hours=horizon)
    train_origins = pd.date_range(
        y.index[0] + pd.Timedelta(hours=MIN_HISTORY_HOURS),
        train_last_origin,
        freq="D",
    )

    # LightGBM
    train_table = build_table(y, train_origins, horizon)
    test_table = build_table(y, test_origins, horizon)
    model = lgbm_fit(train_table)
    pred_lgbm = lgbm_predict(model, test_table)

    # Seasonal naive and SARIMA, per origin
    test_pos0 = y.index.get_loc(test_start)
    params = sarima_fit(
        vals[test_pos0 - SARIMA_WINDOW_HOURS : test_pos0],
        SARIMA_ORDER,
        SARIMA_SEASONAL_ORDER,
    )
    pred_snaive, pred_sarima = [], []
    for origin in test_origins:
        pos = y.index.get_loc(origin)
        pred_snaive.append(seasonal_naive(vals, pos, horizon, SEASON_HOURS))
        window = vals[pos - SARIMA_WINDOW_HOURS : pos]
        pred_sarima.append(
            sarima_forecast(window, params, SARIMA_ORDER, SARIMA_SEASONAL_ORDER, horizon)
        )
    pred_snaive = np.concatenate(pred_snaive)
    pred_sarima = np.concatenate(pred_sarima)

    actual = test_table["target"].to_numpy(dtype=float)
    preds = {
        "seasonal_naive": pred_snaive,
        "sarima": pred_sarima,
        "lightgbm": pred_lgbm,
    }
    fold = {
        "test_start": str(test_start),
        "test_end_exclusive": str(test_end),
        "n_origins": len(test_origins),
        "n_points": int(actual.size),
        "n_train_origins": len(train_origins),
        "sarima_params": [round(float(p), 6) for p in params],
    }
    for name in MODELS:
        fold[name] = {
            "mae": mae(actual, preds[name]),
            "mape": mape(actual, preds[name]),
        }
    frame = pd.DataFrame(
        {
            "actual": actual,
            "seasonal_naive": pred_snaive,
            "sarima": pred_sarima,
            "lightgbm": pred_lgbm,
        },
        index=test_table.index,
    )
    return fold, frame


def run_backtest(
    y: pd.Series,
    horizon: int = HORIZON_HOURS,
    n_folds: int = N_FOLDS,
    fold_days: int = FOLD_DAYS,
) -> tuple[list[dict], dict[int, pd.DataFrame]]:
    folds, frames = [], {}
    for k, start in enumerate(fold_test_starts(y.index, n_folds, fold_days), start=1):
        fold, frame = run_fold(y, start, fold_days, horizon)
        fold["fold"] = k
        folds.append(fold)
        frames[k] = frame
    return folds, frames


def summarise(folds: list[dict]) -> dict:
    summary = {}
    for name in MODELS:
        m_mean, m_std = mean_std([f[name]["mae"] for f in folds])
        p_mean, p_std = mean_std([f[name]["mape"] for f in folds])
        summary[name] = {
            "mae_mean": m_mean,
            "mae_std": m_std,
            "mape_mean": p_mean,
            "mape_std": p_std,
        }
    # Paired, fold-by-fold comparison of LightGBM against the two baselines.
    paired = {}
    for base in ("sarima", "seasonal_naive"):
        gains = [100.0 * (f[base]["mae"] - f["lightgbm"]["mae"]) / f[base]["mae"] for f in folds]
        diffs = [f[base]["mae"] - f["lightgbm"]["mae"] for f in folds]
        g_mean, g_std = mean_std(gains)
        d_mean, d_std = mean_std(diffs)
        paired[f"lightgbm_vs_{base}"] = {
            "relative_mae_gain_pct_per_fold": [round(g, 4) for g in gains],
            "relative_mae_gain_pct_mean": g_mean,
            "relative_mae_gain_pct_std": g_std,
            "mae_diff_mwh_per_fold": [round(d, 4) for d in diffs],
            "mae_diff_mwh_mean": d_mean,
            "mae_diff_mwh_std": d_std,
            "folds_lightgbm_better": int(sum(d > 0 for d in diffs)),
            "n_folds": len(folds),
        }
    return {"by_model": summary, "paired": paired}


def plot_forecast(frame: pd.DataFrame, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(frame.index, frame["actual"], color="black", lw=1.4, label="actual")
    ax.plot(frame.index, frame["lightgbm"], lw=1.0, label="LightGBM")
    ax.plot(frame.index, frame["sarima"], lw=1.0, label="SARIMA")
    ax.plot(frame.index, frame["seasonal_naive"], lw=0.9, ls="--", label="seasonal naive")
    ax.set_title(title)
    ax.set_ylabel("demand (MWh)")
    ax.legend(loc="upper left", ncol=4, fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--data", type=Path, default=Path("data/raw/elia_total_load_2024.csv")
    )
    parser.add_argument("--results", type=Path, default=Path("results.json"))
    parser.add_argument("--figure", type=Path, default=Path("figures/forecast_fold4.png"))
    args = parser.parse_args()

    t0 = time.time()
    y, clean_stats = load_demand_csv(args.data)
    folds, frames = run_backtest(y)
    last = max(frames)
    plot_forecast(
        frames[last],
        args.figure,
        f"Fold {last}: day-ahead forecasts (horizon {HORIZON_HOURS} h), "
        f"{FOLD_DAYS} days, Belgian total load 2024",
    )
    results = {
        "data": {
            "file": args.data.name,
            "sha256": _sha256(args.data),
            "period_start": str(y.index[0]),
            "period_end": str(y.index[-1]),
            **clean_stats,
        },
        "config": {
            "horizon_hours": HORIZON_HOURS,
            "season_hours": SEASON_HOURS,
            "sarima_order": list(SARIMA_ORDER),
            "sarima_seasonal_order": list(SARIMA_SEASONAL_ORDER),
            "sarima_window_hours": SARIMA_WINDOW_HOURS,
            "n_folds": N_FOLDS,
            "fold_days": FOLD_DAYS,
            "origin": "00:00 UTC daily",
            "lightgbm_params": LGBM_PARAMS,
        },
        "folds": folds,
        "summary": summarise(folds),
        "figure": str(args.figure.as_posix()),
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "statsmodels": version("statsmodels"),
            "lightgbm": version("lightgbm"),
        },
        "runtime_seconds": round(time.time() - t0, 1),
    }
    args.results.write_text(json.dumps(results, indent=2), encoding="utf-8")
    for f in folds:
        line = "  ".join(f"{m}={f[m]['mae']:.1f}" for m in MODELS)
        print(f"fold {f['fold']} MAE: {line}")
    print(f"wrote {args.results} and {args.figure}")


if __name__ == "__main__":
    main()
