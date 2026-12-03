"""Load and clean the hourly demand series (UTC, MWh)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

MAX_GAP_HOURS = 3  # longer gaps raise an error instead of being filled


def load_demand_csv(path: str | Path) -> tuple[pd.Series, dict]:
    """Read the CSV written by data/download_data.py.

    Returns an hourly, gap-free UTC series named ``demand_mwh`` and a small
    dict with cleaning statistics (rows read, hours imputed).
    """
    df = pd.read_csv(path)
    if not {"period_utc", "demand_mwh"}.issubset(df.columns):
        raise ValueError("expected columns period_utc, demand_mwh")
    idx = pd.to_datetime(df["period_utc"], utc=True)
    s = pd.Series(df["demand_mwh"].astype(float).to_numpy(), index=idx, name="demand_mwh")
    s = s[~s.index.duplicated(keep="first")].sort_index()
    return clean_hourly(s)


def clean_hourly(s: pd.Series) -> tuple[pd.Series, dict]:
    """Reindex to a full hourly grid and fill short gaps by linear interpolation."""
    if not isinstance(s.index, pd.DatetimeIndex) or s.index.tz is None:
        raise ValueError("index must be a timezone-aware DatetimeIndex")
    full = pd.date_range(s.index.min(), s.index.max(), freq="h", tz="UTC")
    reindexed = s.reindex(full)
    n_missing = int(reindexed.isna().sum())
    # Longest run of consecutive NaNs must be short enough to interpolate safely.
    runs = reindexed.isna().astype(int)
    group = (runs.diff().fillna(0) != 0).cumsum()
    longest = int(runs.groupby(group).sum().max()) if n_missing else 0
    if longest > MAX_GAP_HOURS:
        raise ValueError(f"gap of {longest} h exceeds MAX_GAP_HOURS={MAX_GAP_HOURS}")
    filled = reindexed.interpolate(method="linear", limit=MAX_GAP_HOURS).bfill().ffill()
    if filled.isna().any():
        raise ValueError("unfilled values remain after cleaning")
    stats = {
        "rows_read": int(len(s)),
        "hours_total": int(len(full)),
        "hours_imputed": n_missing,
        "longest_gap_hours": longest,
    }
    return filled.rename("demand_mwh"), stats
