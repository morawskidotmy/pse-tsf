"""Tests for the PSE record parsing and cached panel."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from psetsf import data


def test_parse_maps_value_and_baseline():
    records = [
        {
            "dtime_utc": "2026-01-01 00:15:00",
            "load_actual": 15000.5,
            "load_fcst": 14800.0,
            "business_date": "2026-01-01",
        },
        {
            "dtime_utc": "2026-01-01 00:30:00",
            "load_actual": None,
            "load_fcst": 14900.0,
            "business_date": "2026-01-01",
        },
    ]
    frame = data._parse(records, data.SERIES["load"])
    assert list(frame.columns) == data.COLUMNS
    assert frame["timestamp"].iloc[0] == pd.Timestamp("2026-01-01 00:15:00")
    assert frame["value"].iloc[0] == pytest.approx(15000.5)
    assert np.isnan(frame["value"].iloc[1])
    assert frame["baseline"].iloc[1] == pytest.approx(14900.0)


def test_parse_price_without_baseline_column():
    records = [{"dtime_utc": "2026-01-01 00:15:00", "rce_pln": 500.0, "business_date": "2026-01-01"}]
    frame = data._parse(records, data.SERIES["price"])
    assert frame["baseline"].isna().all()
    assert frame["value"].iloc[0] == pytest.approx(500.0)


def test_parse_empty():
    frame = data._parse([], data.SERIES["load"])
    assert frame.empty


def test_roundtrip_series_shift(tmp_path):
    records = [
        {"dtime_utc": f"2026-01-01 {h:02d}:{m:02d}:00", "load_actual": 1000.0 + h, "load_fcst": 900.0,
         "business_date": "2026-01-01"}
        for h in range(0, 2)
        for m in (0, 15, 30, 45)
    ]
    frame = data._parse(records, data.SERIES["load"])
    path = tmp_path / "raw" / "kse-load.parquet"
    path.parent.mkdir(parents=True)
    frame.to_parquet(path, index=False)

    series = data.load_series(tmp_path, "load")
    # PSE labels by interval end, the bench uses interval starts.
    assert series.index.min() == pd.Timestamp("2025-12-31 23:45:00")
    assert series.iloc[1] == pytest.approx(1000.0)
