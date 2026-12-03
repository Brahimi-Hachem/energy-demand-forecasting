"""Three forecasters: seasonal naive, SARIMA (fixed parameters), LightGBM.

All three produce ``horizon`` values for targets ``origin .. origin + horizon - 1``
using only history strictly before ``origin``.
"""

from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import FEATURE_COLUMNS

WEEK_HOURS = 168


def seasonal_naive(
    vals: np.ndarray, pos: int, horizon: int, season: int = WEEK_HOURS
) -> np.ndarray:
    """Forecast ``y[t] = y[t - season]``. Needs ``horizon <= season``."""
    if horizon > season:
        raise ValueError("horizon must not exceed the season length")
    idx = np.arange(pos, pos + horizon) - season
    if idx.max() >= pos:
        raise AssertionError("seasonal lag reaches the forecast origin (leakage)")
    return vals[idx]


def _sarimax_cls():
    # Imported lazily: statsmodels is only needed for the SARIMA baseline.
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    return SARIMAX


def sarima_fit(window: np.ndarray, order: tuple, seasonal_order: tuple) -> np.ndarray:
    """Estimate SARIMA parameters on ``window`` (history only). Returns the params."""
    SARIMAX = _sarimax_cls()
    model = SARIMAX(
        window,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = model.fit(disp=False, maxiter=200)
    return np.asarray(res.params)


def sarima_forecast(
    window: np.ndarray,
    params: np.ndarray,
    order: tuple,
    seasonal_order: tuple,
    horizon: int,
) -> np.ndarray:
    """Forecast ``horizon`` steps after ``window`` with fixed ``params``.

    The Kalman filter is run over ``window`` only, so the state at the end
    reflects data up to the origin. Parameters are not re-estimated here.
    """
    SARIMAX = _sarimax_cls()
    model = SARIMAX(
        window,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = model.filter(params)
        return np.asarray(res.forecast(horizon))


LGBM_PARAMS = {
    "objective": "regression",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 20,
    "seed": 42,
    "deterministic": True,
    "force_col_wise": True,
    "num_threads": 1,
    "verbosity": -1,
}
LGBM_ROUNDS = 400


def lgbm_fit(table: pd.DataFrame) -> lgb.Booster:
    """Fit a single direct model on the training table (see features.build_table)."""
    data = lgb.Dataset(table[FEATURE_COLUMNS].astype(float), table["target"].astype(float))
    return lgb.train(LGBM_PARAMS, data, num_boost_round=LGBM_ROUNDS)


def lgbm_predict(model: lgb.Booster, table: pd.DataFrame) -> np.ndarray:
    return np.asarray(model.predict(table[FEATURE_COLUMNS].astype(float)))
