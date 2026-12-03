import numpy as np
import pandas as pd

from energy_demand_forecasting.features import FEATURE_COLUMNS, build_table, origin_features

from .conftest import make_series


def test_features_do_not_depend_on_future_values():
    y = make_series(days=30)
    origin = y.index[15 * 24]  # 15 days in: enough history for 336 h lags
    horizon = 24
    base = origin_features(y, origin, horizon)

    future_changed = y.copy()
    pos = y.index.get_loc(origin)
    future_changed.iloc[pos:] = future_changed.iloc[pos:] + 1_000.0
    changed = origin_features(future_changed, origin, horizon)

    pd.testing.assert_frame_equal(base[FEATURE_COLUMNS], changed[FEATURE_COLUMNS])
    # The target does move, which shows the check is sensitive to the future.
    assert not np.allclose(base["target"], changed["target"])


def test_long_horizon_uses_only_past_same_hour_values():
    y = make_series(days=30)
    origin = y.index[15 * 24]
    feats = origin_features(y, origin, horizon=72)
    pos = y.index.get_loc(origin)
    vals = y.to_numpy()
    # Step 30 (day 2, hour 6) uses the latest same-hour value before the origin: 2 days back.
    k = 30
    assert np.isclose(feats.iloc[k]["same_hour_last_known"], vals[pos + k - 48])
    assert feats.iloc[k]["horizon_step"] == k


def test_requires_enough_history():
    y = make_series(days=30)
    try:
        origin_features(y, y.index[100], horizon=24)
    except ValueError as err:
        assert "336" in str(err)
    else:
        raise AssertionError("expected ValueError")


def test_build_table_shape_and_columns():
    y = make_series(days=30)
    origins = pd.date_range(y.index[15 * 24], y.index[20 * 24], freq="D", tz="UTC")
    table = build_table(y, origins, horizon=24)
    assert len(table) == len(origins) * 24
    assert set(FEATURE_COLUMNS).issubset(table.columns)
    assert table["target"].notna().all()
