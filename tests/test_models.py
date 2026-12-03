import numpy as np
import pandas as pd
import pytest

from energy_demand_forecasting.features import build_table
from energy_demand_forecasting.models import (
    lgbm_fit,
    lgbm_predict,
    sarima_fit,
    sarima_forecast,
    seasonal_naive,
)

from .conftest import make_series


def test_seasonal_naive_copies_one_week_earlier():
    y = make_series(days=30)
    vals = y.to_numpy()
    pos = 20 * 24
    pred = seasonal_naive(vals, pos, horizon=24)
    np.testing.assert_allclose(pred, vals[pos - 168 : pos - 168 + 24])


def test_seasonal_naive_rejects_horizon_beyond_season():
    try:
        seasonal_naive(np.zeros(1000), 500, horizon=169)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")


def test_sarima_fixed_params_forecast_is_finite_and_sized():
    # Skipped (with reason) when statsmodels cannot load its compiled code.
    pytest.importorskip("statsmodels.tsa.statespace.sarimax")
    y = make_series(days=30).to_numpy()
    window = y[-336:]
    order, seas = (1, 0, 1), (1, 1, 1, 24)
    params = sarima_fit(window, order, seas)
    fc = sarima_forecast(window, params, order, seas, horizon=24)
    assert fc.shape == (24,)
    assert np.isfinite(fc).all()
    # Synthetic series is ~100 MWh with a daily cycle, so forecasts should be in range.
    assert 80 < fc.mean() < 120


def test_lgbm_trains_and_predicts_on_synthetic():
    y = make_series(days=40)
    origins = pd.date_range(y.index[15 * 24], y.index[30 * 24], freq="D", tz="UTC")
    train = build_table(y, origins, horizon=24)
    model = lgbm_fit(train)
    pred = lgbm_predict(model, train)
    assert pred.shape == (len(train),)
    mae_in_sample = np.mean(np.abs(pred - train["target"].to_numpy()))
    assert mae_in_sample < 3.0  # daily + weekly cycle is easy to learn
