import pandas as pd
import pytest

from energy_demand_forecasting import backtest

from .conftest import make_series


def test_fold_starts_are_consecutive_and_end_at_series_end():
    y = make_series(days=60)
    starts = backtest.fold_test_starts(y.index, n_folds=2, fold_days=10)
    assert starts[1] - starts[0] == pd.Timedelta(days=10)
    assert starts[1] + pd.Timedelta(days=10) == y.index[-1] + pd.Timedelta(hours=1)


def test_fold_starts_reject_short_series():
    y = make_series(days=30)
    with pytest.raises(ValueError):
        backtest.fold_test_starts(y.index, n_folds=4, fold_days=28)


def test_run_backtest_small_end_to_end():
    pytest.importorskip("statsmodels.tsa.statespace.sarimax")
    y = make_series(days=40)
    folds, frames = backtest.run_backtest(y, horizon=24, n_folds=2, fold_days=5)
    assert len(folds) == 2
    summary = backtest.summarise(folds)
    for name in backtest.MODELS:
        assert summary["by_model"][name]["mae_mean"] >= 0
    for f in folds:
        assert f["n_points"] == f["n_origins"] * 24
        for name in backtest.MODELS:
            assert f[name]["mae"] >= 0
    assert set(frames) == {1, 2}
    assert all(f["n_train_origins"] > 0 for f in folds)
