"""Shared synthetic hourly series (no real data needed for tests)."""

import numpy as np
import pandas as pd
import pytest


def make_series(days: int = 60, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=days * 24, freq="h", tz="UTC")
    h = np.arange(len(idx))
    daily = 5.0 * np.sin(2 * np.pi * h / 24)
    weekly = 3.0 * np.sin(2 * np.pi * h / 168)
    noise = rng.normal(0, 0.5, len(idx))
    values = 100.0 + daily + weekly + noise
    return pd.Series(values, index=idx, name="demand_mwh")


@pytest.fixture
def synthetic_series() -> pd.Series:
    return make_series()
