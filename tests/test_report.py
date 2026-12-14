"""Smoke test for the report writer (charts + HTML + markdown)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from psetsf import bench, report
from psetsf.data import FREQ


def _fixture():
    index = pd.date_range("2026-01-01", periods=5 * 96, freq=FREQ)
    rng = np.random.default_rng(0)
    series_map = {
        "load": pd.Series(
            15000 + 3000 * np.sin(np.arange(len(index)) * 2 * np.pi / 96) + rng.normal(0, 100, len(index)),
            index=index,
            name="load",
        )
    }
    series = series_map["load"]
    records, latest = [], []
    for origin in bench.origins_for(series, days=2, horizon=96):
        timestamps = pd.date_range(origin, periods=96, freq=FREQ)
        actual = series.reindex(timestamps).to_numpy()
        for model, scale in [("seasonal-naive", 1.0), ("chronos3-zero-shot", 0.7), ("chronos3-ft", 0.5)]:
            median = actual + rng.normal(0, 100 * scale, 96)
            for step, timestamp in enumerate(timestamps):
                records.append(
                    {
                        "series_id": "load",
                        "origin": origin,
                        "model": model,
                        "step": step,
                        "timestamp": timestamp,
                        "actual": actual[step],
                        "median": median[step],
                        "lo": median[step] - 200 * scale,
                        "hi": median[step] + 200 * scale,
                    }
                )
    origin = series.index.max() + pd.Timedelta(minutes=15)
    for model in ("seasonal-naive", "chronos3-zero-shot", "chronos3-ft"):
        for step, timestamp in enumerate(pd.date_range(origin, periods=96, freq=FREQ)):
            latest.append(
                {
                    "series_id": "load",
                    "origin": origin,
                    "model": model,
                    "step": step,
                    "timestamp": timestamp,
                    "actual": np.nan,
                    "median": 15000 + step,
                    "lo": 14500 + step,
                    "hi": 15500 + step,
                }
            )
    predictions = pd.DataFrame(records)
    return series_map, predictions, pd.DataFrame(latest)


def test_write_report(tmp_path):
    series_map, predictions, latest = _fixture()
    scores = bench.skill_vs_baseline(bench.score(predictions, series_map))
    meta = {
        "run_id": "test",
        "model_id": "amazon/chronos-3-tiny",
        "context_length": 672,
        "horizon": 96,
        "origins": 2,
    }
    index_path = report.write_report(
        out_dir=tmp_path,
        scores=scores,
        predictions=predictions,
        latest=latest,
        series_map=series_map,
        profile=bench.horizon_profile(predictions),
        daily=bench.daily_accuracy(predictions),
        meta=meta,
        train_history=[{"step": 1, "loss": 3.0}, {"step": 2, "loss": 2.0, "val_loss": 2.5}],
        history_path=None,
    )
    html = index_path.read_text()
    markdown = (tmp_path / "README.md").read_text()
    assert "PSE × Chronos-3 forecast bench" in html
    assert "Chronos-3 fine-tuned" in markdown
    for name in ("forecast_load.png", "lead_load.png", "daily_load.png", "calibration_load.png", "skill.png"):
        assert (tmp_path / "assets" / name).exists()
    assert (tmp_path / "metrics.csv").exists()
    assert (tmp_path / "predictions.csv").exists()


def test_append_history(tmp_path):
    scores = pd.DataFrame(
        {
            "series": ["load", "price"],
            "model": ["chronos3-ft", "chronos3-ft"],
            "mae": [10.0, 20.0],
            "mase": [0.5, 0.7],
            "n_origins": [2, 2],
        }
    )
    meta = {"run_id": "2026-01-01", "model_id": "amazon/chronos-3-tiny"}
    path = tmp_path / "history.csv"
    report.append_history(path, scores, meta)
    report.append_history(path, scores, {**meta, "run_id": "2026-01-02"})
    history = pd.read_csv(path)
    assert len(history) == 4
    assert history["run"].nunique() == 2
