"""Leakage-free features for direct multi-step forecasts from a forecast origin.

A forecast origin ``O`` is the first hour that is forecast. Only values strictly
before ``O`` (the last one is ``O - 1h``) may be used. Every feature for target
time ``t = O + k`` (step ``k``, 0-based) is built from positions ``< pos(O)``
of the series, or from the calendar (which is known in advance).

The helper ``origin_features`` reads the series by integer position and never
touches ``vals[pos:]``. ``tests/test_features.py`` checks this by changing the
future and asserting the features do not move.
"""

from __future__ import annotations

import pandas as pd

FEATURE_COLUMNS = [
    "horizon_step",
    "same_hour_last_known",  # demand at t - 24*m, latest same-hour value before O
    "lag_168",  # demand one week before t
    "lag_336",  # demand two weeks before t
    "last_value",  # demand at O - 1h
    "mean_last_24h",
    "mean_last_168h",
    "hour",
    "dayofweek",
    "month",
    "is_weekend",
]


def origin_features(y: pd.Series, origin: pd.Timestamp, horizon: int) -> pd.DataFrame:
    """Features for the ``horizon`` target hours starting at ``origin``.

    Requires ``origin`` to be in ``y.index`` and at least 336 hours of history.
    Lags that would reach ``origin`` or later raise an error, so a future value
    can never leak in silently.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    pos = y.index.get_loc(origin)
    if pos < 336:
        raise ValueError("need at least 336 hours of history before the origin")
    vals = y.to_numpy(dtype=float)
    hist_end = pos  # exclusive: only vals[:pos] is observed at the origin

    last_value = vals[hist_end - 1]
    mean_24 = vals[hist_end - 24 : hist_end].mean()
    mean_168 = vals[hist_end - 168 : hist_end].mean()

    rows = []
    for k in range(horizon):
        t_pos = pos + k
        t = y.index[t_pos]
        m = k // 24 + 1  # smallest whole-day lag that lies before the origin
        same_hour = t_pos - 24 * m
        lag168 = t_pos - 168
        lag336 = t_pos - 336
        for idx in (same_hour, lag168, lag336):
            if idx >= hist_end:
                raise AssertionError("lag reaches the forecast origin (leakage)")
        rows.append(
            {
                "origin": origin,
                "target_time": t,
                "horizon_step": k,
                "same_hour_last_known": vals[same_hour],
                "lag_168": vals[lag168],
                "lag_336": vals[lag336],
                "last_value": last_value,
                "mean_last_24h": mean_24,
                "mean_last_168h": mean_168,
                "hour": t.hour,
                "dayofweek": t.day_of_week,
                "month": t.month,
                "is_weekend": int(t.day_of_week >= 5),
                "target": vals[t_pos],
            }
        )
    return pd.DataFrame(rows).set_index("target_time")


def build_table(y: pd.Series, origins: pd.DatetimeIndex, horizon: int) -> pd.DataFrame:
    """Stack ``origin_features`` for many origins (training table)."""
    if len(origins) == 0:
        return pd.DataFrame(columns=FEATURE_COLUMNS + ["origin", "target"])
    frames = [origin_features(y, o, horizon) for o in origins]
    return pd.concat(frames, axis=0)


def feature_matrix(table: pd.DataFrame) -> pd.DataFrame:
    """Return only model inputs, in a fixed column order."""
    return table[FEATURE_COLUMNS].astype(float)

