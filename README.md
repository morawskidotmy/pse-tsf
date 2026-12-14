<div align="center">
  <img src="docs/icon.svg" width="96" alt="pse-tsf icon">

  # pse-tsf

  *Fine-tune Chronos-3 on Polish Power System data, backtest it honestly, publish the charts*

  [![Python](https://img.shields.io/badge/Python-3.11%2B-3776ab?style=flat-square&logo=python&logoColor=white)](https://www.python.org)
  [![uv](https://img.shields.io/badge/managed_with-uv-de1d21?style=flat-square)](https://docs.astral.sh/uv/)
  [![Chronos-3](https://img.shields.io/badge/model-Chronos--3-d97706?style=flat-square)](https://huggingface.co/amazon/chronos-3-base)
  [![Data](https://img.shields.io/badge/data-PSE%20API-059669?style=flat-square)](https://api.raporty.pse.pl/api/openapi)
  [![License](https://img.shields.io/badge/License-AGPL--3.0-blue?style=flat-square)](LICENSE)

  [Latest results](reports/README.md) • [How it works](#how-it-works) • [Usage](#usage) • [Metrics](#what-is-measured)

</div>

**pse-tsf** trains [Chronos-3](https://huggingface.co/amazon/chronos-3-base) — Amazon's time-series
foundation model — on 15-minute data from the public [PSE Data API](https://api.raporty.pse.pl/api)
(Polish transmission system operator), backtests it against actuals on unseen days, and writes a
report with the next-24 h forecast and current accuracy into [`reports/`](reports/README.md).

```
PSE API ─► data/ (parquet cache) ─► full fine-tune ─► rolling-origin backtest ─► reports/
 load, price    incremental cache      Chronos-3          14 days, out-of-sample   charts + metrics
```

## Features

- **Real grid data, no toy sets** — national load and day-ahead clearing price, ~87k 15-minute
  steps each since 2024-06, refreshed incrementally (PSE corrections replace older rows).
- **Full fine-tuning of Chronos-3** — every weight, AdamW with warmup + cosine decay, gradient
  clipping, chronological validation split and best-checkpoint restore.
- **Honest evaluation** — training stops before the first backtest origin, so every scored forecast
  is out-of-sample; PSE's own operational load forecast is included as a strong baseline.
- **Probabilistic metrics** — MASE, pinball loss and 80 % interval coverage next to plain MAE.
- **Report you can commit** — PNG charts, a styled `index.html`, a GitHub-rendered `README.md`,
  and one row per run in `history.csv` so accuracy can be tracked over time.
- **One command** — `psetsf run` fetches, trains, backtests, forecasts and reports; `--push` also
  uploads the checkpoint to the Hugging Face Hub with a generated model card.

## Quick start

```bash
uv sync                                              # CPU-only torch is pinned
uv run psetsf fetch                                  # ~90k rows/series into data/
uv run psetsf run --model-size tiny --steps 300      # fine-tune + backtest + report
open reports/index.html
```

On an 8-core CPU the `tiny` (25M) run takes a few minutes. `base` (473M) is ~35 min for 600
steps; `large` (1.5B) needs a GPU.

> [!TIP]
> `--skip-fetch` reuses the cached panel, `--skip-train --model-dir models/<run>/model` re-forecasts
> with an existing checkpoint. That pair is the daily job: fetch new PSE data, re-forecast, refresh
> the report.

## Usage

Common options for every command: `--data-dir data --models-dir models --reports-dir reports
--series load,price`.

```bash
psetsf fetch [--since YYYY-MM-DD]
psetsf run   [--model-size tiny|mini|small|base|large] [--steps N] [--lr 5e-5]
             [--context-length 672] [--horizon 96] [--days 14]
             [--device cpu|cuda] [--threads 8] [--push] [--repo-id USER/REPO]
psetsf upload --model-dir models/<run>/model [--repo-id USER/REPO]
```

| flag | default | meaning |
|---|---|---|
| `--series` | `load,price` | comma-separated series to fetch/forecast |
| `--context-length` | `672` | steps of history the model reads (7 days) |
| `--horizon` | `96` | steps forecast (`96` = 24 h at 15 min) |
| `--days` | `14` | rolling-origin backtest length, one forecast per day |
| `--stride` | `96` | spacing of training windows |
| `--batch-size` / `--steps` / `--lr` | `8` / `300` / `5e-5` | optimizer settings |
| `--eval-every` / `--max-val-windows` | `50` / `60` | validation cadence and cost cap |
| `--push` | off | upload the fine-tuned checkpoint to the HF Hub |

**Fine-tune a bigger model on a GPU and publish it:**

```bash
uv run psetsf run --model-size base --device cuda --steps 2000 --batch-size 32 \
  --push --repo-id morawski/chronos-3-base-pse
```

**Refresh only the forecast with the existing model:**

```bash
uv run psetsf run --skip-train --model-dir models/20261214-2109-base/model --days 7
```

## How it works

1. **Fetch** — OData paging over `api.raporty.pse.pl/api`, cached per entity in
   `data/raw/<entity>.parquet`; the last three business days are refetched to pick up corrections.
2. **Windows** — `[672 context | 96 horizon]` windows every 24 h over the training span; mixed
   series share one model because Chronos-3 normalises each window internally.
3. **Fine-tune** — the upstream release has no training script, but `Chronos3Model.forward` returns
   its quantile loss when given `future_target`, so a plain PyTorch loop trains every weight.
4. **Backtest** — for each of the last `--days` days, forecast the next 24 h from midnight UTC and
   score it against actuals the model has never seen. Models: fine-tuned, zero-shot, seasonal naive
   and PSE's own forecast.
5. **Report** — forecast chart with a 10–90 % band, error and interval coverage by lead time, daily
   MAE per origin, skill vs naive, training loss, and a cross-run history chart.

> [!NOTE]
> PSE labels each 15-minute value by the *end* of its interval and publishes UTC timestamps; the
> bench shifts the index back one step so a day runs `00:00 … 23:45` UTC. Price values are the
> day-ahead market clearing price (RCE), so the newest day is already published — forecasts still
> only read context strictly before their origin.

## What is measured

| metric | why it is there |
|---|---|
| MAE / RMSE / bias | plain accuracy in the series' own unit |
| MASE | MAE scaled by in-sample seasonal-naive error, comparable across load and price |
| pinball (0.1/0.5/0.9) | rewards calibrated quantiles, not just a point forecast |
| 80 % coverage | share of actuals inside the 10–90 % band (target: 80 %) |
| vs naive | relative MAE; `< 1.0` beats repeating yesterday |

## Data

| series | endpoint | field | unit | baseline |
|---|---|---|---|---|
| `load` | [`/kse-load`](https://api.raporty.pse.pl/api/kse-load) | `load_actual` | MW | `load_fcst` |
| `price` | [`/rce-pln`](https://api.raporty.pse.pl/api/rce-pln) | `rce_pln` | PLN/MWh | – |

The API contract is published as OpenAPI at
[`api.raporty.pse.pl/api/openapi`](https://api.raporty.pse.pl/api/openapi); the UI is at
[`api.raporty.pse.pl`](https://api.raporty.pse.pl/).

## Project layout

```
src/psetsf/
  api.py      PSE client (OData $filter / $orderby / nextLink paging)
  data.py     series catalog, parquet cache, panel + baseline builders
  train.py    Chronos-3 full fine-tuning loop
  bench.py    forecasters, rolling-origin backtest, metrics
  report.py   matplotlib charts, reports/index.html, reports/README.md
  upload.py   Hugging Face Hub push with a generated model card
  cli.py      psetsf fetch | run | upload
tests/        offline tests (no network, no model downloads)
reports/      latest charts, metrics and the rendered report
```

## Development

```bash
uv run pytest -q        # offline tests: no network, no model downloads
uv run ruff check .     # lint
```

> [!IMPORTANT]
> `reports/` and `models/` have different roles: `reports/` is committed and is the public result of
> the bench; `models/` holds full checkpoints (hundreds of MB to GB) and is gitignored — publish
> those to the Hub with `--push` instead.
