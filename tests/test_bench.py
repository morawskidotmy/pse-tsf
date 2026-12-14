"""Tests for the backtest protocol and metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from psetsf import bench
from psetsf.data import FREQ


def make_series(days: int = 5, start: str = "2026-01-01") -> pd.Series:
    index = pd.date_range(start, periods=days * 96, freq=FREQ)
    values = 100 + 10 * np.sin(np.arange(len(index)) * 2 * np.pi / 96)
    return pd.Series(values, index=index, name="load")


def test_context_is_strictly_before_origin():
    series = make_series()
    context, timestamps = bench._context(series, pd.Timestamp("2026-01-03"), context=8)
    assert len(context) == 8
    assert timestamps[-1] == pd.Timestamp("2026-01-02 23:45")
    assert (timestamps < pd.Timestamp("2026-01-03")).all()


def test_seasonal_naive_repeats_yesterday():
    series = make_series()
    origin = pd.Timestamp("2026-01-03")
    forecast = bench.SeasonalNaive().predict(series, origin, horizon=96)
    expected = series.loc[pd.Timestamp("2026-01-02") : pd.Timestamp("2026-01-02 23:45")].to_numpy()
    np.testing.assert_allclose(forecast.median, expected)


def test_origins_for_last_complete_days():
    index = pd.date_range("2026-01-01", periods=10 * 96, freq=FREQ)
    series = pd.Series(np.arange(len(index), dtype=float), index=index)
    origins = bench.origins_for(series, days=3, horizon=96)
    assert origins == [pd.Timestamp("2026-01-08"), pd.Timestamp("2026-01-09"), pd.Timestamp("2026-01-10")]


def test_origins_for_skips_incomplete_day():
    index = pd.date_range("2026-01-01", periods=3 * 96 - 8, freq=FREQ)
    series = pd.Series(np.arange(len(index), dtype=float), index=index)
    origins = bench.origins_for(series, days=2, horizon=96)
    assert origins == [pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-02")]


def test_score_perfect_forecast():
    series = make_series()
    origin = pd.Timestamp("2026-01-04")
    timestamps = pd.date_range(origin, periods=96, freq=FREQ)
    actual = series.reindex(timestamps).to_numpy()
    predictions = pd.DataFrame(
        {
            "series_id": "load",
            "origin": origin,
            "model": "oracle",
            "step": np.arange(96),
            "timestamp": timestamps,
            "actual": actual,
            "median": actual,
            "lo": actual - 1,
            "hi": actual + 1,
        }
    )
    scores = bench.score(predictions, {"load": series})
    row = scores.iloc[0]
    assert row["mae"] == pytest.approx(0.0)
    assert row["mase"] == pytest.approx(0.0)
    assert row["coverage80"] == pytest.approx(1.0)


def test_skill_vs_baseline():
    scores = pd.DataFrame(
        {
            "series": ["load", "load"],
            "model": ["seasonal-naive", "chronos3-ft"],
            "mae": [10.0, 5.0],
        }
    )
    result = bench.skill_vs_baseline(scores)
    assert result.loc[result["model"] == "chronos3-ft", "mae_vs_baseline"].iloc[0] == pytest.approx(0.5)


def test_run_backtest_shapes_and_columns():
    series = make_series()
    predictions = bench.run_backtest(
        {"load": series},
        {"seasonal-naive": bench.SeasonalNaive()},
        days=2,
        horizons=96,
    )
    assert set(predictions.columns) == {
        "series_id",
        "origin",
        "model",
        "step",
        "timestamp",
        "actual",
        "median",
        "lo",
        "hi",
    }
    assert len(predictions) == 2 * 96
    assert predictions["actual"].notna().all()
