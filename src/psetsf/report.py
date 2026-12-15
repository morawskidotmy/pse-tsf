"""Charts and the HTML report that gets committed to the repo."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import SERIES

LOCAL_TZ = "Europe/Warsaw"
DISPLAY = {
    "chronos3-ft": "Chronos-3 fine-tuned",
    "chronos3-zero-shot": "Chronos-3 zero-shot",
    "pse-forecast": "PSE forecast",
    "seasonal-naive": "Seasonal naive",
}
COLORS = {
    "chronos3-ft": "#d97706",
    "chronos3-zero-shot": "#2563eb",
    "pse-forecast": "#059669",
    "seasonal-naive": "#64748b",
}
INK = "#0f172a"
MUTED = "#64748b"
GRID = "#e2e8f0"
PAPER = "#ffffff"


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": PAPER,
            "axes.facecolor": PAPER,
            "axes.edgecolor": GRID,
            "axes.labelcolor": MUTED,
            "axes.titlecolor": INK,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "font.size": 10,
            "savefig.dpi": 150,
            "svg.fonttype": "none",
        }
    )


def _local(index):
    """UTC-naive timestamps → Europe/Warsaw for display (scalar or index)."""
    if isinstance(index, pd.Timestamp):
        return index.tz_localize("UTC").tz_convert(LOCAL_TZ) if index.tz is None else index.tz_convert(LOCAL_TZ)
    index = pd.DatetimeIndex(index)
    if index.tz is None:
        index = index.tz_localize("UTC")
    return index.tz_convert(LOCAL_TZ)


def _fmt(series: pd.Series, unit: str) -> str:
    spec = unit
    return f"{spec}"


def _label(key: str) -> str:
    spec = SERIES.get(key)
    return spec.label if spec else key


def _unit(key: str) -> str:
    spec = SERIES.get(key)
    return spec.unit if spec else ""


def chart_forecast(
    latest: pd.DataFrame,
    actual: pd.Series,
    key: str,
    path: Path,
    *,
    context_hours: int = 72,
) -> None:
    """Recent actuals plus the 24 h forecast of every model."""
    origin = latest["timestamp"].min()
    start = origin - pd.Timedelta(hours=context_hours)
    history = actual[(actual.index >= start) & (actual.index < origin)]

    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.plot(_local(history.index), history.to_numpy(), color=INK, lw=1.6, label="Actual")
    ax.axvline(_local(origin), color=MUTED, lw=1, ls=":", label=None)
    ax.annotate(
        "forecast origin",
        xy=(_local(origin), 0.98),
        xycoords=("data", "axes fraction"),
        xytext=(4, 0),
        textcoords="offset points",
        color=MUTED,
        fontsize=8,
        va="top",
    )

    order = [name for name in ("pse-forecast", "seasonal-naive", "chronos3-zero-shot", "chronos3-ft") if name in set(latest["model"])]
    for model in order:
        block = latest[latest["model"] == model].sort_values("timestamp")
        if block.empty:
            continue
        x = _local(block["timestamp"])
        color = COLORS.get(model, INK)
        if model == "chronos3-ft" and block["lo"].notna().all():
            ax.fill_between(
                x,
                block["lo"],
                block["hi"],
                color=color,
                alpha=0.16,
                lw=0,
                label="Chronos-3 fine-tuned 10–90%",
            )
        ax.plot(x, block["median"], color=color, lw=2 if model == "chronos3-ft" else 1.5, marker="o", ms=2.5, label=DISPLAY.get(model, model))

    observed = latest.dropna(subset=["actual"])
    if not observed.empty:
        ax.plot(
            _local(observed["timestamp"]),
            observed["actual"],
            color=INK,
            lw=1.6,
            ls="--",
            label="Actual (during horizon)",
        )

    ax.set_title(f"{_label(key)} — next 24 hours from {_local(pd.DatetimeIndex([origin]))[0]:%Y-%m-%d %H:%M} {LOCAL_TZ}")
    ax.set_ylabel(_unit(key))
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=12, tz=LOCAL_TZ))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %H:%M", tz=LOCAL_TZ))
    ax.xaxis.set_minor_locator(mdates.HourLocator(interval=3, tz=LOCAL_TZ))
    ax.margins(x=0.01)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=4)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_error_by_lead(profile: pd.DataFrame, key: str, path: Path) -> None:
    block = profile[profile["series_id"] == key]
    if block.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for model, group in block.groupby("model"):
        group = group.sort_values("lead_hours")
        ax.plot(
            group["lead_hours"],
            group["abs_error"],
            color=COLORS.get(model, INK),
            lw=2 if model == "chronos3-ft" else 1.5,
            label=DISPLAY.get(model, model),
        )
    ax.set_title(f"{_label(key)} — mean absolute error by lead time")
    ax.set_xlabel("lead time (hours)")
    ax.set_ylabel(f"MAE [{_unit(key)}]")
    ax.set_xlim(0, block["lead_hours"].max())
    ax.legend(ncols=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_daily_accuracy(daily: pd.DataFrame, key: str, path: Path) -> None:
    block = daily[daily["series_id"] == key]
    if block.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 3.8))
    width = 0.8 / max(block["model"].nunique(), 1)
    models = list(block["model"].unique())
    for i, model in enumerate(models):
        group = block[block["model"] == model].sort_values("origin")
        x = np.arange(len(group)) + (i - (len(models) - 1) / 2) * width
        ax.bar(
            x,
            group["abs_error"],
            width=width * 0.92,
            color=COLORS.get(model, INK),
            label=DISPLAY.get(model, model),
        )
    origins = sorted(block["origin"].unique())
    ax.set_xticks(np.arange(len(origins)))
    ax.set_xticklabels([f"{ts:%d %b}" for ts in origins], fontsize=8)
    ax.set_ylim(0, block["abs_error"].max() * 1.12)
    ax.set_title(f"{_label(key)} — 24 h MAE per forecast origin")
    ax.set_ylabel(f"MAE [{_unit(key)}]")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=4)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_skill(scores: pd.DataFrame, path: Path) -> None:
    block = scores.dropna(subset=["mae_vs_baseline"])
    if block.empty:
        return
    keys = list(block["series"].unique())
    fig, axes = plt.subplots(1, len(keys), figsize=(5.6 * len(keys), 3.4), squeeze=False)
    for ax, key in zip(axes[0], keys, strict=True):
        sub = block[block["series"] == key].sort_values("mae_vs_baseline", ascending=True)
        colors = [COLORS.get(m, INK) for m in sub["model"]]
        bars = ax.barh([DISPLAY.get(m, m) for m in sub["model"]], sub["mae_vs_baseline"], color=colors)
        ax.axvline(1.0, color=MUTED, lw=1, ls="--")
        for bar, value in zip(bars, sub["mae_vs_baseline"], strict=True):
            ax.text(value + 0.01, bar.get_y() + bar.get_height() / 2, f"{value:.2f}×", va="center", fontsize=9, color=INK)
        ax.set_title(f"{_label(key)}\nvs seasonal naive (MAE)", fontsize=11)
        ax.set_xlabel("relative MAE (lower is better)")
        ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_calibration(predictions: pd.DataFrame, key: str, path: Path) -> None:
    block = predictions[(predictions["series_id"] == key) & predictions["lo"].notna()]
    if block.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 3.4))
    for model, group in block.groupby("model"):
        inside = (group["actual"] >= group["lo"]) & (group["actual"] <= group["hi"])
        coverage = inside.groupby(group["step"]).mean()
        ax.plot(
            coverage.index / 4,
            coverage.to_numpy() * 100,
            color=COLORS.get(model, INK),
            lw=2 if model == "chronos3-ft" else 1.5,
            label=DISPLAY.get(model, model),
        )
    ax.axhline(80, color=MUTED, lw=1, ls="--")
    ax.set_ylim(0, 100)
    ax.set_title(f"{_label(key)} — 10–90% interval coverage by lead time (target 80%)")
    ax.set_xlabel("lead time (hours)")
    ax.set_ylabel("coverage (%)")
    ax.legend(ncols=3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_training(history: list[dict] | None, path: Path) -> bool:
    if not history:
        return False
    frame = pd.DataFrame(history)
    if frame.empty or "loss" not in frame:
        return False
    series_keys = [key for key in frame.get("series", pd.Series(dtype=str)).unique() if isinstance(key, str)]
    keys = series_keys or [None]
    fig, axes = plt.subplots(1, len(keys), figsize=(6 * len(keys), 3.2), squeeze=False, sharey=True)
    for ax, key in zip(axes[0], keys, strict=True):
        block = frame[frame["series"] == key] if key is not None else frame
        loss = block["loss"].rolling(15, min_periods=1).mean()
        ax.plot(block["step"], block["loss"], color=COLORS["chronos3-ft"], lw=0.6, alpha=0.3, label="_nolegend_")
        ax.plot(block["step"], loss, color=COLORS["chronos3-ft"], lw=1.6, label="train quantile loss")
        ax.set_xlabel("step")
        ax.set_ylabel("train quantile loss")
        ax.set_title(f"Fine-tuning — {_label(key)}" if key else "Fine-tuning")
        axis = ax
        if "val_mae" in block and block["val_mae"].notna().any():
            axis = ax.twinx()
            axis.plot(
                block["step"],
                block["val_mae"],
                color=COLORS["chronos3-zero-shot"],
                lw=1.8,
                marker="o",
                ms=3,
                label="validation median MAE",
            )
            axis.set_ylabel("validation median MAE")
        lines = ax.get_lines() + (axis.get_lines() if axis is not ax else [])
        ax.legend(lines, [line.get_label() for line in lines], loc="best")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def chart_run_history(history: pd.DataFrame, path: Path) -> bool:
    if history.empty or history["run"].nunique() < 2:
        return False
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for key, group in history.groupby("series"):
        ax.plot(pd.to_datetime(group["run"]), group["mae_ft"], marker="o", ms=3, lw=1.5, label=_label(key))
    ax.set_title("Fine-tuned Chronos-3 — 24 h MAE per bench run")
    ax.set_ylabel("MAE")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def _table(scores: pd.DataFrame, key: str) -> str:
    block = scores[scores["series"] == key].copy()
    if block.empty:
        return "<p>No results.</p>"
    block["model"] = block["model"].map(lambda m: DISPLAY.get(m, m))
    block = block.sort_values("mae")
    columns = {
        "model": "Model",
        "mae": "MAE",
        "rmse": "RMSE",
        "mase": "MASE",
        "pinball": "Pinball",
        "coverage80": "80% cover",
        "smape": "sMAPE",
        "mae_vs_baseline": "vs naive",
    }
    view = block[[c for c in columns if c in block.columns]].rename(columns=columns)
    if "MAE" in view:
        view["MAE"] = view["MAE"].map(lambda v: f"{v:,.1f}")
    if "RMSE" in view:
        view["RMSE"] = view["RMSE"].map(lambda v: f"{v:,.1f}")
    for column in ("MASE", "Pinball", "sMAPE"):
        if column in view:
            view[column] = view[column].map(lambda v: "–" if pd.isna(v) else f"{v:.3f}")
    if "vs naive" in view:
        view["vs naive"] = view["vs naive"].map(lambda v: "–" if pd.isna(v) else f"{v:.2f}×")
    if "80% cover" in view:
        view["80% cover"] = view["80% cover"].map(lambda v: "–" if pd.isna(v) else f"{v * 100:.0f}%")
    return view.to_html(index=False, classes="metrics", border=0, escape=False)


def write_report(
    *,
    out_dir: Path,
    scores: pd.DataFrame,
    predictions: pd.DataFrame,
    latest: pd.DataFrame,
    series_map: dict[str, pd.Series],
    profile: pd.DataFrame,
    daily: pd.DataFrame,
    meta: dict,
    train_history: list[dict] | None = None,
    history_path: Path | None = None,
) -> Path:
    _style()
    out_dir = Path(out_dir)
    assets = out_dir / "assets"
    assets.mkdir(parents=True, exist_ok=True)

    for stale in assets.glob("*.png"):
        stale.unlink()

    keys = [key for key in series_map if key in set(latest["series_id"])]
    for key in keys:
        chart_forecast(latest[latest["series_id"] == key], series_map[key], key, assets / f"forecast_{key}.png")
        chart_error_by_lead(profile, key, assets / f"lead_{key}.png")
        chart_daily_accuracy(daily, key, assets / f"daily_{key}.png")
        chart_calibration(predictions, key, assets / f"calibration_{key}.png")
    chart_skill(scores, assets / "skill.png")
    has_training = chart_training(train_history, assets / "training.png")

    history = pd.DataFrame()
    if history_path is not None and Path(history_path).exists():
        history = pd.read_csv(history_path)
    has_history = chart_run_history(history, assets / "history.png")

    scores.to_csv(out_dir / "metrics.csv", index=False)
    latest.to_csv(out_dir / "predictions.csv", index=False)
    predictions.to_csv(out_dir / "backtest.csv", index=False)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))

    generated = datetime.now(UTC).astimezone().strftime("%Y-%m-%d %H:%M %Z")
    tiles = "".join(
        f"""
      <div class="tile">
        <div class="tile-label">{_label(key)}</div>
        <div class="tile-value">{row['mae']:,.0f}<span> {_unit(key)}</span></div>
        <div class="tile-sub">MASE {row['mase']:.2f} · {row['mae_vs_baseline']:.2f}× naive</div>
      </div>"""
        for key in keys
        for _, row in scores[(scores["series"] == key) & (scores["model"] == "chronos3-ft")].iterrows()
        if not pd.isna(row.get("mase"))
    )

    sections = []
    for key in keys:
        sections.append(
            f"""
    <h2>{_label(key)} <span class="unit">[{_unit(key)}]</span></h2>
    <figure><img src="assets/forecast_{key}.png" alt="{_label(key)} forecast"></figure>
    {_table(scores, key)}
    <div class="grid2">
      <figure><img src="assets/lead_{key}.png" alt="error by lead time"></figure>
      <figure><img src="assets/calibration_{key}.png" alt="interval coverage"></figure>
    </div>
    <figure><img src="assets/daily_{key}.png" alt="daily accuracy"></figure>
"""
        )

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Forecasting the Polish grid with Chronos-3</title>
<style>
  :root {{ color-scheme: light; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; padding: 40px 24px 64px; font: 15px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif; color: {INK}; background: #f8fafc; }}
  main {{ max-width: 1080px; margin: 0 auto; }}
  h1 {{ font-size: 30px; margin: 0 0 6px; letter-spacing: -0.02em; }}
  h2 {{ font-size: 20px; margin: 44px 0 12px; }}
  .unit {{ color: {MUTED}; font-weight: 400; font-size: 14px; }}
  .sub {{ color: {MUTED}; margin: 0 0 24px; }}
  .tiles {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin: 24px 0 8px; }}
  .tile {{ background: {PAPER}; border: 1px solid {GRID}; border-radius: 12px; padding: 14px 16px; }}
  .tile-label {{ color: {MUTED}; font-size: 12px; text-transform: uppercase; letter-spacing: .06em; }}
  .tile-value {{ font-size: 28px; font-weight: 650; letter-spacing: -0.02em; }}
  .tile-value span {{ font-size: 13px; font-weight: 400; color: {MUTED}; }}
  .tile-sub {{ color: {MUTED}; font-size: 12px; }}
  figure {{ margin: 0 0 18px; background: {PAPER}; border: 1px solid {GRID}; border-radius: 12px; padding: 10px; }}
  figure img {{ width: 100%; display: block; }}
  .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
  @media (max-width: 820px) {{ .grid2 {{ grid-template-columns: 1fr; }} }}
  table.metrics {{ width: 100%; border-collapse: collapse; background: {PAPER}; border: 1px solid {GRID}; border-radius: 12px; overflow: hidden; font-size: 13px; margin-bottom: 18px; }}
  table.metrics th {{ text-align: right; font-weight: 600; color: {MUTED}; padding: 8px 10px; border-bottom: 1px solid {GRID}; background: #fbfdff; }}
  table.metrics td {{ text-align: right; padding: 8px 10px; border-bottom: 1px solid #f1f5f9; font-variant-numeric: tabular-nums; }}
  table.metrics th:first-child, table.metrics td:first-child {{ text-align: left; }}
  table.metrics tr:last-child td {{ border-bottom: 0; }}
  .meta {{ display: grid; grid-template-columns: max-content 1fr; gap: 4px 18px; font-size: 13px; color: {MUTED}; background: {PAPER}; border: 1px solid {GRID}; border-radius: 12px; padding: 14px 18px; }}
  .meta dt {{ color: {MUTED}; }}
  .meta dd {{ margin: 0; color: {INK}; }}
  code {{ background: #eef2f7; padding: 1px 5px; border-radius: 4px; font-size: 12px; }}
  footer {{ margin-top: 48px; color: {MUTED}; font-size: 12px; }}
  a {{ color: #1d4ed8; }}
</style>
</head>
<body>
<main>
  <h1>PSE × Chronos-3 forecast bench</h1>
  <p class="sub">Forecasting Polish national load and day-ahead prices with Chronos-3 — fine-tuned versus untrained, a seasonal naive and PSE's own forecast. One 24-hour forecast per day, scored on actuals the model never saw. Last run {generated}.</p>

  <div class="tiles">{tiles}</div>

  {'<figure><img src="assets/skill.png" alt="skill vs seasonal naive"></figure>' if (assets / "skill.png").exists() else ''}
  {'<figure><img src="assets/training.png" alt="training loss"></figure>' if has_training else ''}
  {'<figure><img src="assets/history.png" alt="accuracy across runs"></figure>' if has_history else ''}

  {''.join(sections)}

  <h2>Run protocol</h2>
  <dl class="meta">
    <dt>Model</dt><dd><code>{meta.get('model_id', '')}</code> · {meta.get('params', '')}</dd>
    <dt>Fine-tuning</dt><dd>{meta.get('fine_tune', '')}</dd>
    <dt>Context / horizon</dt><dd>{meta.get('context_length', '')} steps ({int(meta.get('context_length', 0) / 4)} h) → {meta.get('horizon', '')} steps ({int(meta.get('horizon', 0) / 4)} h)</dd>
    <dt>Backtest</dt><dd>rolling origin, one forecast per day, {meta.get('origins', '')} origins</dd>
    <dt>Data</dt><dd>{meta.get('data_range', '')}</dd>
    <dt>Train windows</dt><dd>{meta.get('train_windows', '')} · {meta.get('steps', '')} steps · lr {meta.get('lr', '')}</dd>
    <dt>Runtime</dt><dd>{meta.get('runtime', '')}</dd>
    <dt>Source</dt><dd>PSE Data API <code>api.raporty.pse.pl</code> · <code>chronos-forecasting</code> {meta.get('chronos_version', '')}</dd>
  </dl>

  <footer>Actuals and PSE forecasts come from the public PSE API; RCE is the Polish day-ahead market clearing price. Updated by running <code>uv run psetsf run</code>.</footer>
</main>
</body>
</html>
"""
    index = out_dir / "index.html"
    index.write_text(html)
    (out_dir / "README.md").write_text(_markdown(scores, meta, keys, has_training, has_history, generated))
    return index


def _markdown(scores: pd.DataFrame, meta: dict, keys: list[str], has_training: bool, has_history: bool, generated: str) -> str:
    """GitHub-rendered version of the report (``reports/README.md``)."""
    lines = [
        "# Forecast results",
        "",
        "Chronos-3, fine-tuned on two and a half years of Polish grid data, forecasting the next 24 hours",
        "of national load and day-ahead price. Each forecast was made once a day and scored on what",
        "actually happened — the model had never seen those hours.",
        "",
        f"*Last run {generated} · `{meta.get('model_id', '')}`, "
        f"{meta.get('origins', '')} daily forecasts*",
        "",
    ]
    for key in keys:
        block = scores[scores["series"] == key]
        if block.empty:
            continue
        lines += [
            f"## {_label(key)} [{_unit(key)}]",
            "",
            f"![{_label(key)} next 24 h](assets/forecast_{key}.png)",
            "",
            "| model | MAE | RMSE | MASE | pinball | 80% coverage | vs naive |",
            "|---|---|---|---|---|---|---|",
        ]
        for _, row in block.sort_values("mae").iterrows():
            coverage = "–" if pd.isna(row["coverage80"]) else f"{row['coverage80'] * 100:.0f}%"
            lines.append(
                f"| {DISPLAY.get(row['model'], row['model'])} | {row['mae']:,.1f} | {row['rmse']:,.1f} | "
                f"{row['mase']:.3f} | {row['pinball']:.3f} | {coverage} | "
                f"{row['mae_vs_baseline']:.2f}× |"
            )
        lines += [
            "",
            f"![{_label(key)} error by lead time](assets/lead_{key}.png)",
            "",
            f"![{_label(key)} daily accuracy](assets/daily_{key}.png)",
            "",
        ]
    lines += ["## Skill vs seasonal naive", "", "![skill](assets/skill.png)", ""]
    if has_training:
        lines += ["## Fine-tuning", "", "![training loss](assets/training.png)", ""]
    if has_history:
        lines += ["## Accuracy across runs", "", "![history](assets/history.png)", ""]
    lines += [
        "## Run details",
        "",
        f"- Reads the previous **{int(meta.get('context_length', 0) / 4)} hours**, forecasts the next "
        f"**{int(meta.get('horizon', 0) / 4)} hours** at 15-minute resolution (UTC).",
        f"- One forecast per day for **{meta.get('origins', '')} days**, each scored on unseen actuals.",
        f"- Data: {meta.get('data_range', '')}.",
        f"- Fine-tuning: all weights, {meta.get('steps', '')} steps at lr {meta.get('lr', '')} over "
        f"{meta.get('train_windows', '')} windows, on `{meta.get('device', '')}` in {meta.get('runtime', '')}.",
        f"- Inference: {meta.get('inference', 'native 15-minute resolution')} for both models.",
        f"- Built with `chronos-forecasting` {meta.get('chronos_version', '')}; data from the public "
        "PSE API (`api.raporty.pse.pl`).",
        "",
    ]
    return "\n".join(lines)


def append_history(history_path: Path, scores: pd.DataFrame, meta: dict) -> None:
    """One row per run and series, so accuracy over time can be charted."""
    ft = scores[(scores["model"] == "chronos3-ft") & scores["mae"].notna()]
    if ft.empty:
        return
    run = meta.get("run_id") or datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ")
    rows = [
        {
            "run": run,
            "series": row["series"],
            "model_id": meta.get("model_id", ""),
            "mae_ft": row["mae"],
            "mase_ft": row.get("mase"),
            "origins": row.get("n_origins"),
        }
        for _, row in ft.iterrows()
    ]
    frame = pd.DataFrame(rows)
    path = Path(history_path)
    if path.exists():
        existing = pd.read_csv(path)
        frame = pd.concat([existing, frame], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
