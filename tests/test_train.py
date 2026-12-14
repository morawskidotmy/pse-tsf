"""Tests for window building (no model is loaded here)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from psetsf import train
from psetsf.data import FREQ


def make_series(days: int = 20, name: str = "load") -> pd.Series:
    index = pd.date_range("2026-01-01", periods=days * 96, freq=FREQ)
    return pd.Series(np.arange(len(index), dtype=float), index=index, name=name)


def test_build_windows_alignment():
    series = make_series()
    contexts, targets, ids = train.build_windows(
        {"load": series}, context_length=96, horizon=24, stride=24
    )
    assert contexts.shape[1] == 96
    assert targets.shape[1] == 24
    assert set(ids) == {"load"}
    # windows are contiguous: context + horizon == 120 consecutive values
    np.testing.assert_allclose(contexts[0], np.arange(96))
    np.testing.assert_allclose(targets[0], np.arange(96, 120))
    np.testing.assert_allclose(contexts[1][-24:], targets[0])
    assert len(contexts) == (len(series) - 24 - 96) // 24 + 1


def test_build_windows_respects_end_before():
    series = make_series()
    cutoff = pd.Timestamp("2026-01-10")
    contexts, targets, _ = train.build_windows(
        {"load": series}, context_length=96, horizon=24, stride=96, end_before=cutoff
    )
    assert len(contexts) == (len(pd.date_range("2026-01-01", cutoff, freq=FREQ)) - 120) // 96 + 1


def test_build_windows_multiple_series_and_cap():
    series_map = {"load": make_series(name="load"), "price": make_series(name="price")}
    contexts, _, ids = train.build_windows(
        series_map, context_length=48, horizon=16, stride=48, max_windows=5
    )
    assert len(contexts) == 10
    assert (ids == "load").sum() == 5 and (ids == "price").sum() == 5


def test_build_windows_rejects_short_series():
    with pytest.raises(ValueError):
        train.build_windows({"load": make_series(days=1)}, context_length=96, horizon=96, stride=96)
