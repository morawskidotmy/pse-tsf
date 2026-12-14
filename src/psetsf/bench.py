"""Rolling-origin backtest protocol and accuracy metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd

from .data import FREQ, SERIES

HORIZON_DEFAULT = 96  # one day of 15-minute steps
CONTEXT_DEFAULT = 672  # seven days
SEASON = HORIZON_DEFAULT


@dataclass
class Forecast:
    median: np.ndarray
    lo: np.ndarray | None = None
    hi: np.ndarray | None = None


class Forecaster(Protocol):
    name: str

    def predict(self, series: pd.Series, origin: pd.Timestamp, horizon: int) -> Forecast: ...


def _context(series: pd.Series, origin: pd.Timestamp, context: int) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """The ``context`` most recent values ending at ``origin``, and their timestamps."""
    end = series.index.searchsorted(origin, side="left")
    start = max(0, end - context)
    window = series.iloc[start:end]
    return window.to_numpy(dtype=float), pd.DatetimeIndex(window.index)


class SeasonalNaive:
    """``y(t) = y(t - 24h)``; intervals from the in-sample naive error distribution."""

    name = "seasonal-naive"

    def __init__(self, season: int = SEASON) -> None:
        self.season = season

    def predict(self, series: pd.Series, origin: pd.Timestamp, horizon: int) -> Forecast:
        history, _ = _context(series, origin, self.season)
        last_season = history[-self.season :]
        median = np.resize(last_season, horizon)

        errors = (series - series.shift(self.season)).dropna().to_numpy(dtype=float)
        q_lo, q_hi = (np.quantile(errors, [0.1, 0.9]) if len(errors) > 10 else (-np.nan, np.nan))
        return Forecast(median=median, lo=median + q_lo, hi=median + q_hi)


class PSEForecast:
    """PSE's own operational forecast for the horizon (load endpoint only)."""

    name = "pse-forecast"

    def __init__(self, forecast_series: pd.Series | None) -> None:
        self.forecast_series = forecast_series

    def predict(self, series: pd.Series, origin: pd.Timestamp, horizon: int) -> Forecast:
        if self.forecast_series is None:
            raise ValueError("no PSE forecast available for this series")
        timestamps = pd.date_range(origin, periods=horizon, freq=FREQ)
        median = self.forecast_series.reindex(timestamps).to_numpy(dtype=float)
        return Forecast(median=median)


class ChronosForecaster:
    """A (fine-tuned or zero-shot) Chronos-3 pipeline."""

    def __init__(
        self,
        pipeline,
        name: str,
        *,
        context_length: int = CONTEXT_DEFAULT,
        quantile_levels: tuple[float, float] = (0.1, 0.9),
        batch_size: int = 32,
        context_upsampling: bool = False,
        symmetric_averaging: bool = False,
    ) -> None:
        self.pipeline = pipeline
        self.name = name
        self.context_length = context_length
        self.quantile_levels = quantile_levels
        self.batch_size = batch_size
        # Chronos-3 upsamples short histories 4x by default (it was pretrained on many
        # resolutions). Fine-tuning here happens at the native 15-minute resolution, so the
        # bench runs both models the same way: no upsampling.
        self.context_upsampling = context_upsampling
        # ``symmetric_averaging`` averages each forecast with the negation of the forecast of the
        # negated series. It assumes the checkpoint stayed symmetric around zero, which a
        # fine-tune on positive-only data does not preserve, so the bench switches it off for
        # every model instead of silently favouring one.
        self.symmetric_averaging = symmetric_averaging

    def predict(self, series: pd.Series, origin: pd.Timestamp, horizon: int) -> Forecast:
        history, timestamps = _context(series, origin, self.context_length)
        context_df = pd.DataFrame(
            {"item_id": series.name, "timestamp": timestamps, "target": history}
        )
        levels = [self.quantile_levels[0], 0.5, self.quantile_levels[1]]
        prediction = self.pipeline.predict_df(
            context_df,
            prediction_length=horizon,
            quantile_levels=levels,
            id_column="item_id",
            timestamp_column="timestamp",
            target="target",
            batch_size=self.batch_size,
            cross_learning=False,
            limit_prediction_length=False,
            context_upsampling=self.context_upsampling,
            symmetric_averaging=self.symmetric_averaging,
        )
        prediction = prediction.sort_values("timestamp")
        low, mid, high = (str(level) for level in levels)
        return Forecast(
            median=prediction[mid].to_numpy(dtype=float),
            lo=prediction[low].to_numpy(dtype=float),
            hi=prediction[high].to_numpy(dtype=float),
        )


def origins_for(series: pd.Series, *, days: int, horizon: int) -> list[pd.Timestamp]:
    """Starts of the last ``days`` complete days of ``series`` (UTC midnight)."""
    last = series.index.max()
    complete_day = last.floor("D")
    if complete_day + pd.Timedelta(FREQ) * (horizon - 1) > last:
        complete_day -= pd.Timedelta(days=1)
    return [complete_day - pd.Timedelta(days=offset) for offset in range(days - 1, -1, -1)]


def run_backtest(
    series_map: dict[str, pd.Series],
    forecasters: dict[str, Forecaster],
    *,
    horizons: int = HORIZON_DEFAULT,
    days: int = 14,
    origin: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Forecast every origin for every (series, forecaster) pair, long format."""
    records = []
    for key, series in series_map.items():
        origins = [origin] if origin is not None else origins_for(series, days=days, horizon=horizons)
        for when in origins:
            timestamps = pd.date_range(when, periods=horizons, freq=FREQ)
            actuals = series.reindex(timestamps).to_numpy(dtype=float)
            for name, forecaster in forecasters.items():
                try:
                    forecast = forecaster.predict(series, when, horizons)
                except Exception as exc:  # keep the bench running; report the failure
                    print(f"[bench] {name} failed on {key} @ {when}: {exc}")
                    continue
                for step, timestamp in enumerate(timestamps):
                    records.append(
                        {
                            "series_id": key,
                            "origin": when,
                            "model": name,
                            "step": step,
                            "timestamp": timestamp,
                            "actual": float(actuals[step]),
                            "median": float(forecast.median[step]),
                            "lo": float(forecast.lo[step]) if forecast.lo is not None else np.nan,
                            "hi": float(forecast.hi[step]) if forecast.hi is not None else np.nan,
                        }
                    )
    return pd.DataFrame.from_records(records)


def _pinball(actual: np.ndarray, preds: np.ndarray, level: float) -> float:
    diff = actual - preds
    return float(np.mean(np.maximum(level * diff, (level - 1) * diff)))


def score(predictions: pd.DataFrame, series_map: dict[str, pd.Series]) -> pd.DataFrame:
    """Per (series, model) accuracy, with MASE scaled by the in-sample seasonal naive error."""
    rows = []
    for (key, model), group in predictions.groupby(["series_id", "model"], sort=False):
        group = group.dropna(subset=["actual", "median"])
        if group.empty:
            continue
        actual = group["actual"].to_numpy(dtype=float)
        median = group["median"].to_numpy(dtype=float)
        error = actual - median
        series = series_map[key]
        naive_error = (series - series.shift(SEASON)).dropna().abs()
        scale = float(naive_error.mean()) if len(naive_error) else np.nan
        metrics = {
            "series": key,
            "model": model,
            "n_forecasts": int(group[["origin", "step"]].drop_duplicates().shape[0]),
            "n_origins": int(group["origin"].nunique()),
            "mae": float(np.mean(np.abs(error))),
            "rmse": float(np.sqrt(np.mean(error**2))),
            "bias": float(np.mean(error)),
            "mase": float(np.mean(np.abs(error)) / scale) if scale else np.nan,
        }
        if group["lo"].notna().any():
            lo = group["lo"].to_numpy(dtype=float)
            hi = group["hi"].to_numpy(dtype=float)
            metrics["coverage80"] = float(np.mean((actual >= lo) & (actual <= hi)))
            metrics["pinball"] = (
                _pinball(actual, lo, 0.1) + _pinball(actual, median, 0.5) + _pinball(actual, hi, 0.9)
            ) / 3
            metrics["smape"] = float(
                np.mean(2 * np.abs(error) / (np.abs(actual) + np.abs(median)).clip(1e-9))
            )
        else:
            metrics["coverage80"] = np.nan
            metrics["pinball"] = _pinball(actual, median, 0.5) * 2
            metrics["smape"] = np.nan
        rows.append(metrics)
    return pd.DataFrame.from_records(rows)


def skill_vs_baseline(scores: pd.DataFrame, baseline: str = "seasonal-naive") -> pd.DataFrame:
    """MAE of each model relative to the baseline (lower is better, 1.0 = tie)."""
    base = scores[scores["model"] == baseline].set_index("series")["mae"]
    result = scores.copy()
    result["mae_vs_baseline"] = result.apply(
        lambda row: row["mae"] / base.get(row["series"], np.nan) if base.get(row["series"]) else np.nan, axis=1
    )
    return result


def horizon_profile(predictions: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute error as a function of lead time."""
    frame = predictions.dropna(subset=["actual", "median"]).copy()
    frame["abs_error"] = (frame["actual"] - frame["median"]).abs()
    profile = (
        frame.groupby(["series_id", "model", "step"])["abs_error"].mean().reset_index()
    )
    profile["lead_hours"] = profile["step"] / 4
    return profile


def daily_accuracy(predictions: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute error per origin day, per model."""
    frame = predictions.dropna(subset=["actual", "median"]).copy()
    frame["abs_error"] = (frame["actual"] - frame["median"]).abs()
    return frame.groupby(["series_id", "model", "origin"])["abs_error"].mean().reset_index()


def series_label(key: str) -> str:
    spec = SERIES.get(key)
    return f"{spec.label} [{spec.unit}]" if spec else key
