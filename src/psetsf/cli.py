"""Command line entry point: ``psetsf fetch``, ``psetsf run``, ``psetsf upload``."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from . import bench, data, report, train, upload
from .data import SERIES

MODEL_IDS = {
    "tiny": "amazon/chronos-3-tiny",
    "mini": "amazon/chronos-3-mini",
    "small": "amazon/chronos-3-small",
    "base": "amazon/chronos-3-base",
    "large": "amazon/chronos-3-large",
}

HUB_REPO_SUFFIX = "chronos-3-{size}-pse"


def _keys(value: str) -> list[str]:
    keys = [part.strip() for part in value.split(",") if part.strip()]
    unknown = [key for key in keys if key not in SERIES]
    if unknown:
        raise SystemExit(f"unknown series {unknown}; choose from {sorted(SERIES)}")
    return keys


def _fetch(keys: list[str], data_dir: Path, *, since: str | None = None, log=print) -> None:
    for key in keys:
        spec = SERIES[key]
        started = time.time()
        frame = data.update_series(spec, data_dir, since=since)
        observed = frame.dropna(subset=["value"])
        log(
            f"[fetch] {spec.entity}: {len(frame):,} rows, "
            f"{observed['timestamp'].min()} → {observed['timestamp'].max()} "
            f"({time.time() - started:.1f}s)"
        )
    data.build_panel(data_dir, keys)
    data.build_baseline(data_dir, keys)


def _load(keys: list[str], data_dir: Path) -> tuple[dict[str, pd.Series], dict[str, pd.Series | None]]:
    series_map = {key: data.load_series(data_dir, key) for key in keys}
    baseline_map = {key: data.load_baseline_series(data_dir, key) for key in keys}
    return series_map, baseline_map


def _forecasters(pipelines: dict[str, object], key: str, baseline: pd.Series | None, *, context: int):
    forecasters: dict[str, bench.Forecaster] = {"seasonal-naive": bench.SeasonalNaive()}
    if baseline is not None:
        forecasters["pse-forecast"] = bench.PSEForecast(baseline)
    for name, pipeline in pipelines.items():
        forecasters[name] = bench.ChronosForecaster(pipeline, name, context_length=context)
    return forecasters


def cmd_fetch(args: argparse.Namespace) -> int:
    _fetch(_keys(args.series), Path(args.data_dir), since=args.since)
    summary = data.coverage_summary(Path(args.data_dir), _keys(args.series))
    print(summary.to_string(index=False))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from chronos import Chronos3Pipeline

    started = time.time()
    keys = _keys(args.series)
    data_dir = Path(args.data_dir)
    models_dir = Path(args.models_dir)
    reports_dir = Path(args.reports_dir)
    run_id = datetime.now(UTC).strftime("%Y%m%d-%H%M")
    horizon = args.horizon
    context = args.context_length

    if not args.skip_fetch:
        _fetch(keys, data_dir)
    series_map, baseline_map = _load(keys, data_dir)
    for key, series in series_map.items():
        print(f"[data] {key}: {len(series):,} steps, {series.index.min()} → {series.index.max()}")

    first_origin = min(bench.origins_for(series, days=args.days, horizon=horizon)[0] for series in series_map.values())
    print(f"[bench] backtest origins start {first_origin}, {args.days} days × {horizon} steps")

    model_id = MODEL_IDS[args.model_size]
    zero_shot = Chronos3Pipeline.from_pretrained(model_id, device_map=args.device)
    ft_dirs: dict[str, Path] = {}
    train_summaries: dict[str, dict] = {}
    train_results: dict[str, dict] = {}
    if args.skip_train and not args.model_dir:
        raise SystemExit("--skip-train needs --model-dir")
    if args.skip_train:
        dirs = [Path(part.strip()) for part in args.model_dir.split(",") if part.strip()]
        if len(dirs) == 1:
            dirs = dirs * len(keys)
        if len(dirs) != len(keys):
            raise SystemExit(f"--model-dir: give one directory or {len(keys)} comma-separated ones")
        ft_dirs = dict(zip(keys, dirs, strict=True))
        print(f"[train] reusing checkpoints {ft_dirs}")
    else:
        # one model per series: a joint model lets the harder series (price) dominate the loss
        # and drift the other one away from its pretrained optimum.
        for key in keys:
            config = train.TrainConfig(
                model_id=model_id,
                series=(key,),
                context_length=context,
                horizon=horizon,
                stride=args.stride,
                batch_size=args.batch_size,
                steps=args.steps,
                lr=args.lr,
                eval_every=args.eval_every,
                max_val_windows=args.max_val_windows,
                device=args.device,
                threads=args.threads,
                max_windows_per_series=args.max_windows,
                freeze_encoder=args.freeze_encoder,
            )
            run_dir = models_dir / f"{run_id}-{args.model_size}-{key}"
            result = train.fine_tune(config, {key: series_map[key]}, run_dir, end_before=first_origin)
            ft_dirs[key] = Path(result["model_dir"])
            train_summaries[key] = result["summary"]
            train_results[key] = result
            print(f"[train] {key} checkpoint at {ft_dirs[key]} ({result['summary']['runtime_s']:.0f}s)")

    pipelines: dict[str, dict[str, object]] = {
        key: {
            "chronos3-ft": Chronos3Pipeline.from_pretrained(ft_dirs[key], device_map=args.device),
            "chronos3-zero-shot": zero_shot,
        }
        for key in keys
    }

    backtest_parts = []
    for key in keys:
        forecasters = _forecasters(pipelines[key], key, baseline_map[key], context=context)
        backtest_parts.append(
            bench.run_backtest({key: series_map[key]}, forecasters, horizons=horizon, days=args.days)
        )
    predictions = pd.concat(backtest_parts, ignore_index=True)
    scores = bench.skill_vs_baseline(bench.score(predictions, series_map))

    latest_parts = []
    for key in keys:
        origin = series_map[key].index.max() + pd.Timedelta(minutes=15)
        forecasters = _forecasters(pipelines[key], key, baseline_map[key], context=context)
        latest_parts.append(bench.run_backtest({key: series_map[key]}, forecasters, horizons=horizon, origin=origin))
    latest = pd.concat(latest_parts, ignore_index=True)

    profile = bench.horizon_profile(predictions)
    daily = bench.daily_accuracy(predictions)
    span = {key: series.index for key, series in series_map.items()}
    data_range = " · ".join(
        f"{key}: {index.min():%Y-%m-%d} → {index.max():%Y-%m-%d}" for key, index in span.items()
    )
    kept = [key for key, summary in train_summaries.items() if summary.get("kept_pretrained")]
    if train_summaries:
        scope = (
            "encoder frozen, embedding layers fine-tuned"
            if args.freeze_encoder
            else "full fine-tune, every weight"
        )
        fine_tune = f"{scope}, one model per series"
        if kept:
            fine_tune += f"; kept zero-shot weights for {', '.join(kept)}"
    else:
        fine_tune = "reused checkpoint(s)"
    first_summary = next(iter(train_summaries.values()), {})
    meta = {
        "run_id": run_id,
        "model_id": model_id,
        "params": f"{train.PARAMS.get(model_id, 0) / 1e6:.0f}M parameters",
        "fine_tune": fine_tune,
        "models": {key: str(path) for key, path in ft_dirs.items()},
        "context_length": context,
        "horizon": horizon,
        "days": args.days,
        "origins": args.days,
        "data_range": data_range,
        "train_windows": sum(s["train_windows"] for s in train_summaries.values()) if train_summaries else "reused",
        "steps": first_summary.get("config", {}).get("steps", "–"),
        "lr": first_summary.get("config", {}).get("lr", "–"),
        "runtime": f"{time.time() - started:.0f}s",
        "device": args.device,
        "inference": "native 15-minute resolution; context upsampling and symmetric averaging off",
        "chronos_version": __import__("chronos").__version__,
        "generated": datetime.now(UTC).isoformat(timespec="seconds"),
    }

    train_history = [
        {**entry, "series": key}
        for key, result in train_results.items()
        for entry in result["history"]
    ]
    scores = scores.sort_values(["series", "mae"])
    report.append_history(reports_dir / "history.csv", scores, meta)
    report.write_report(
        out_dir=reports_dir,
        scores=scores,
        predictions=predictions,
        latest=latest,
        series_map=series_map,
        profile=profile,
        daily=daily,
        meta=meta,
        train_history=train_history or None,
        history_path=reports_dir / "history.csv",
    )
    (reports_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(f"[report] wrote {reports_dir / 'index.html'}")
    print(scores.to_string(index=False))

    if args.push:
        repo = args.repo_id or HUB_REPO_SUFFIX.format(size=args.model_size)
        url = upload.push(
            model_dirs=ft_dirs,
            repo_id=repo,
            meta=meta,
            scores=scores,
            report_dir=reports_dir,
            images=["forecast_load.png", "forecast_price.png", "skill.png", "training.png"],
            private=args.private,
        )
        print(f"[upload] {url}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    """Rebuild the charts and pages from the CSVs a previous run left in the report directory."""
    reports_dir = Path(args.reports_dir)
    meta_path = reports_dir / "meta.json"
    meta = json.loads(meta_path.read_text())
    scores = pd.read_csv(reports_dir / "metrics.csv")
    latest = pd.read_csv(reports_dir / "predictions.csv")
    predictions = pd.read_csv(reports_dir / "backtest.csv")
    for frame in (latest, predictions):
        for column in ("timestamp", "origin"):
            if column in frame.columns:
                frame[column] = pd.to_datetime(frame[column])
    keys = _keys(args.series)
    series_map = {key: data.load_series(Path(args.data_dir), key) for key in keys}

    summaries: dict[str, dict] = {}
    history: list[dict] = []
    for key, path in (meta.get("models") or {}).items():
        training = Path(path).parent / "training.json"
        if not training.exists():
            continue
        payload = json.loads(training.read_text())
        summaries[key] = payload["summary"]
        history.extend({**entry, "series": key} for entry in payload["history"])
    if summaries:
        frozen = all(summary["config"].get("freeze_encoder") for summary in summaries.values())
        scope = (
            "encoder frozen, embedding layers fine-tuned" if frozen else "full fine-tune, every weight"
        )
        kept = [key for key, summary in summaries.items() if summary.get("kept_pretrained")]
        meta["fine_tune"] = f"{scope}, one model per series"
        if kept:
            meta["fine_tune"] += f"; kept zero-shot weights for {', '.join(kept)}"

    report.write_report(
        out_dir=reports_dir,
        scores=scores,
        predictions=predictions,
        latest=latest,
        series_map=series_map,
        profile=bench.horizon_profile(predictions),
        daily=bench.daily_accuracy(predictions),
        meta=meta,
        train_history=history or None,
        history_path=reports_dir / "history.csv",
    )
    meta_path.write_text(json.dumps(meta, indent=2, default=str))
    print(f"[report] rebuilt {reports_dir / 'index.html'}")
    return 0


def cmd_upload(args: argparse.Namespace) -> int:
    reports_dir = Path(args.reports_dir)
    scores = pd.read_csv(reports_dir / "metrics.csv")
    meta = json.loads((reports_dir / "meta.json").read_text())
    keys = _keys(args.series)
    dirs = [Path(part.strip()) for part in args.model_dir.split(",") if part.strip()]
    if len(dirs) == 1:
        dirs = dirs * len(keys)
    if len(dirs) != len(keys):
        raise SystemExit(f"--model-dir: give one directory or {len(keys)} comma-separated ones")
    repo = args.repo_id or HUB_REPO_SUFFIX.format(size=args.model_size)
    url = upload.push(
        model_dirs=dict(zip(keys, dirs, strict=True)),
        repo_id=repo,
        meta=meta,
        scores=scores,
        report_dir=reports_dir,
        images=["forecast_load.png", "forecast_price.png", "skill.png", "training.png"],
        private=args.private,
    )
    print(url)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="psetsf",
        description="Chronos-3 forecast bench on PSE (Polish Power System) API data.",
    )
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--series", default="load,price", help="comma separated: load,price")
    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch", help="download/refresh PSE data into the local cache")
    fetch.add_argument("--since", default=None, help="first business date (YYYY-MM-DD)")
    fetch.set_defaults(func=cmd_fetch)

    run = sub.add_parser("run", help="fetch, fine-tune, backtest, forecast and write the report")
    run.add_argument("--model-size", default="tiny", choices=sorted(MODEL_IDS))
    run.add_argument("--steps", type=int, default=300)
    run.add_argument("--lr", type=float, default=5e-5)
    run.add_argument("--batch-size", type=int, default=8)
    run.add_argument("--context-length", type=int, default=672)
    run.add_argument("--horizon", type=int, default=96)
    run.add_argument("--stride", type=int, default=96)
    run.add_argument("--days", type=int, default=14, help="backtest origins (one per day)")
    run.add_argument("--eval-every", type=int, default=50)
    run.add_argument("--max-val-windows", type=int, default=60)
    run.add_argument("--device", default="cpu")
    run.add_argument("--threads", type=int, default=8)
    run.add_argument("--max-windows", type=int, default=None)
    run.add_argument(
        "--freeze-encoder",
        action="store_true",
        help="train only the embedding/frame layers, keeping the pretrained encoder",
    )
    run.add_argument("--skip-fetch", action="store_true")
    run.add_argument("--skip-train", action="store_true", help="reuse --model-dir")
    run.add_argument("--model-dir", default=None)
    run.add_argument("--push", action="store_true", help="upload the fine-tuned model to the HF Hub")
    run.add_argument("--repo-id", default=None)
    run.add_argument("--private", action="store_true")
    run.set_defaults(func=cmd_run)

    up = sub.add_parser("upload", help="upload an existing checkpoint + the current report")
    up.add_argument("--model-dir", required=True)
    up.add_argument("--model-size", default="tiny", choices=sorted(MODEL_IDS))
    up.add_argument("--repo-id", default=None)
    up.add_argument("--private", action="store_true")
    up.set_defaults(func=cmd_upload)

    rebuild = sub.add_parser("report", help="rebuild charts and pages from an existing run")
    rebuild.set_defaults(func=cmd_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    # keep redirected runs watchable: line-buffered stdout
    sys.stdout.reconfigure(line_buffering=True)
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
