"""PSE series catalog and cached local panel.

The bench works on one regular 15-minute grid in UTC. Two PSE endpoints are
used by default:

* ``/kse-load``  - actual national load (``load_actual``, MW) and PSE's own
  operational forecast (``load_fcst``);
* ``/rce-pln``   - day-ahead market clearing price (``rce_pln``, PLN/MWh).

Every fetch is merged into ``data/raw/<entity>.parquet`` so refresh runs are
cheap and corrections published by PSE replace older rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import api

FREQ = "15min"
STEPS_PER_HOUR = 4
DATETIME_COL = "dtime_utc"


@dataclass(frozen=True)
class SeriesSpec:
    key: str
    entity: str
    value_column: str
    label: str
    unit: str
    baseline_column: str | None = None
    baseline_label: str | None = None


SERIES: dict[str, SeriesSpec] = {
    "load": SeriesSpec(
        key="load",
        entity="kse-load",
        value_column="load_actual",
        label="KSE load",
        unit="MW",
        baseline_column="load_fcst",
        baseline_label="PSE forecast",
    ),
    "price": SeriesSpec(
        key="price",
        entity="rce-pln",
        value_column="rce_pln",
        label="RCE day-ahead price",
        unit="PLN/MWh",
    ),
}


COLUMNS = ["timestamp", "value", "baseline", "business_date"]


def _parse(records: list[dict], spec: SeriesSpec) -> pd.DataFrame:
    if not records:
        return pd.DataFrame(columns=COLUMNS)

    frame = pd.DataFrame.from_records(records)
    rename = {DATETIME_COL: "timestamp", spec.value_column: "value"}
    if spec.baseline_column:
        rename[spec.baseline_column] = "baseline"
    frame = frame.rename(columns=rename)
    for column in COLUMNS:
        if column not in frame.columns:
            frame[column] = pd.NA
    frame = frame[COLUMNS]

    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame["baseline"] = pd.to_numeric(frame["baseline"], errors="coerce")
    frame["business_date"] = frame["business_date"].astype(str)
    frame = frame.dropna(subset=["timestamp"]).drop_duplicates("timestamp").sort_values("timestamp")
    return frame.reset_index(drop=True)


def raw_path(data_dir: Path, spec: SeriesSpec) -> Path:
    return Path(data_dir) / "raw" / f"{spec.entity}.parquet"


def update_series(spec: SeriesSpec, data_dir: Path, *, since: str | None = None) -> pd.DataFrame:
    """Fetch (or refresh) one PSE entity and return its cached raw frame."""
    path = raw_path(data_dir, spec)
    cached = pd.read_parquet(path) if path.exists() else None

    if since is None:
        observed = cached.dropna(subset=["value"]) if cached is not None else None
        if observed is not None and not observed.empty:
            # refetch the last three business days: PSE republishes corrections.
            last_day = pd.to_datetime(observed["business_date"]).max() - pd.Timedelta(days=3)
            since = last_day.date().isoformat()
    where = f"business_date ge '{since}'" if since else None
    records = api.fetch(spec.entity, where=where)
    fetched = _parse(records, spec)

    if cached is not None and not cached.empty:
        frame = pd.concat([cached, fetched], ignore_index=True)
        frame = frame.drop_duplicates("timestamp", keep="last").sort_values("timestamp")
    else:
        frame = fetched
    frame = frame.reset_index(drop=True)

    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return frame


def build_panel(data_dir: Path, keys: list[str] | None = None) -> pd.DataFrame:
    """Long panel of actuals: ``series_id``, ``timestamp`` (UTC), ``value``."""
    keys = keys or list(SERIES)
    frames = []
    for key in keys:
        frame = pd.read_parquet(raw_path(data_dir, SERIES[key]))
        frames.append(
            pd.DataFrame(
                {
                    "series_id": key,
                    "timestamp": frame["timestamp"],
                    "value": frame["value"],
                }
            ).dropna()
        )
    panel = pd.concat(frames, ignore_index=True).sort_values(["series_id", "timestamp"])
    panel.to_parquet(Path(data_dir) / "panel.parquet", index=False)
    return panel


def build_baseline(data_dir: Path, keys: list[str] | None = None) -> pd.DataFrame:
    """Long panel of PSE's own published forecasts where available."""
    keys = keys or list(SERIES)
    frames = []
    for key in keys:
        if SERIES[key].baseline_column is None:
            continue
        frame = pd.read_parquet(raw_path(data_dir, SERIES[key]))
        frames.append(
            pd.DataFrame(
                {
                    "series_id": key,
                    "timestamp": frame["timestamp"],
                    "value": frame["baseline"],
                }
            ).dropna()
        )
    if not frames:
        return pd.DataFrame(columns=["series_id", "timestamp", "value"])
    baseline = pd.concat(frames, ignore_index=True).sort_values(["series_id", "timestamp"])
    baseline.to_parquet(Path(data_dir) / "baseline.parquet", index=False)
    return baseline


def load_series(data_dir: Path, key: str) -> pd.Series:
    """The actuals of one series as a 15-minute UTC ``pd.Series``.

    Index labels are interval *starts*: PSE labels each 15-minute value by the
    end of its interval (``00:15`` covers ``00:00-00:15``), so the index is
    shifted back one step to make a business day run ``00:00 .. 23:45``.
    """
    frame = pd.read_parquet(raw_path(data_dir, SERIES[key]))
    series = frame.dropna(subset=["value"]).set_index("timestamp")["value"].sort_index()
    series.index = pd.DatetimeIndex(series.index) - pd.Timedelta(FREQ)
    series.name = key
    return series


def load_baseline_series(data_dir: Path, key: str) -> pd.Series | None:
    spec = SERIES[key]
    if spec.baseline_column is None:
        return None
    frame = pd.read_parquet(raw_path(data_dir, spec))
    series = frame.dropna(subset=["baseline"]).set_index("timestamp")["baseline"].sort_index()
    series.index = pd.DatetimeIndex(series.index) - pd.Timedelta(FREQ)
    series.name = f"{key}_baseline"
    return series


def coverage_summary(data_dir: Path, keys: list[str] | None = None) -> pd.DataFrame:
    rows = []
    for key in keys or list(SERIES):
        series = load_series(data_dir, key)
        rows.append(
            {
                "series": key,
                "label": SERIES[key].label,
                "unit": SERIES[key].unit,
                "first": series.index.min(),
                "last": series.index.max(),
                "steps": len(series),
                "missing_share": float(series.index.to_series().diff().gt(pd.Timedelta(FREQ)).mean()),
            }
        )
    return pd.DataFrame(rows)
