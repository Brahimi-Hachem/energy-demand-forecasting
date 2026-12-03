import numpy as np
import pandas as pd
import pytest

from energy_demand_forecasting.data import clean_hourly, load_demand_csv
from energy_demand_forecasting.metrics import mae, mape, mean_std


def test_clean_fills_short_gap_and_reports_it():
    idx = pd.date_range("2024-01-01", periods=48, freq="h", tz="UTC")
    s = pd.Series(np.arange(48, dtype=float), index=idx)
    s = s.drop(idx[10:12])  # 2-hour gap
    out, stats = clean_hourly(s)
    assert len(out) == 48 and out.isna().sum() == 0
    assert stats["hours_imputed"] == 2
    assert out.iloc[10] == pytest.approx(10.0)


def test_clean_rejects_long_gap():
    idx = pd.date_range("2024-01-01", periods=48, freq="h", tz="UTC")
    s = pd.Series(np.arange(48, dtype=float), index=idx).drop(idx[5:15])
    with pytest.raises(ValueError, match="gap"):
        clean_hourly(s)


def test_mae_and_mape_known_values():
    a = np.array([100.0, 200.0])
    f = np.array([110.0, 180.0])
    assert mae(a, f) == pytest.approx(15.0)
    assert mape(a, f) == pytest.approx(10.0)


def test_mean_std_uses_sample_std():
    m, s = mean_std([1.0, 2.0, 3.0, 4.0])
    assert m == pytest.approx(2.5)
    assert s == pytest.approx(np.std([1, 2, 3, 4], ddof=1))


def test_load_demand_csv_averages_quarter_hours(tmp_path):
    idx = pd.date_range("2024-01-01", periods=8, freq="15min", tz="UTC")  # 2 full hours
    values = [1, 2, 3, 4, 5, 5, 5, 5]
    df = pd.DataFrame({"period_utc": idx.strftime("%Y-%m-%dT%H:%M:%S%z"), "demand_mw": values})
    path = tmp_path / "load.csv"
    df.to_csv(path, index=False)
    out, stats = load_demand_csv(path)
    assert len(out) == 2
    assert out.iloc[0] == pytest.approx(2.5)
    assert out.iloc[1] == pytest.approx(5.0)
    assert stats["input_resolution_minutes"] == 15
