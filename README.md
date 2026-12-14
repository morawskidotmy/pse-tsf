# pse-tsf — Chronos-3 bench on Polish Power System data

Fine-tune **[Chronos-3](https://huggingface.co/amazon/chronos-3-base)** (Amazon's
time-series foundation model) on 15-minute data from the public
**[PSE Data API](https://api.raporty.pse.pl/api)**, backtest it against real
actuals, and publish a report with predictions and current accuracy into
[`reports/`](reports/README.md).

```
PSE API ──► data/ (parquet cache) ──► fine-tune ──► rolling-origin backtest ──► reports/*.png + README.md/index.html
```

## Series

| key | endpoint | target | unit | baseline |
|---|---|---|---|---|
| `load` | `/kse-load` | `load_actual` | MW | PSE's own `load_fcst` |
| `price` | `/rce-pln` | `rce_pln` | PLN/MWh | – |

The API serves 15-minute values labelled by interval end; the bench shifts the
index so a day runs `00:00 … 23:45` UTC. History starts 2024-06-14 (~2.5 years,
~90k steps per series).

## Quickstart

```sh
uv sync                          # CPU-only torch is pinned in pyproject.toml
uv run psetsf fetch             # download/refresh PSE data into data/
uv run psetsf run --model-size tiny --steps 300
open reports/index.html
```

`psetsf run` does everything: fetch → full fine-tune → backtest → next-24 h
forecast → charts and report. Useful flags:

```sh
--model-size {tiny,mini,small,base,large}   # base/large need a GPU to be practical
--steps 300 --lr 5e-5 --batch-size 8
--context-length 672 --horizon 96           # 7 days in, 24 h out, 15-min steps
--days 14                                   # rolling-origin backtest length
--device cuda --threads 8
--push --repo-id <user>/chronos-3-tiny-pse  # also upload the checkpoint to the HF Hub
```

`psetsf upload --model-dir models/<run>/model` re-pushes an existing checkpoint
together with the current report. Uploading needs `hf auth login` (or `HF_TOKEN`).

## What the bench measures

- **Protocol** — rolling origin, one 24 h forecast per day over the last `--days`
  days, scored on actuals the model never saw (fine-tuning stops before the first
  origin).
- **Models** — fine-tuned Chronos-3 (all weights), zero-shot Chronos-3, seasonal
  naive (same quarter-hour yesterday, 10–90 % band from its in-sample errors) and
  PSE's own operational load forecast.
- **Metrics** — MAE, RMSE, bias, MASE (scaled by in-sample seasonal-naive error),
  mean pinball loss at 0.1/0.5/0.9, 80 % interval coverage, sMAPE, and MAE relative
  to seasonal naive.
- **Charts** — next-24 h forecast with a 10–90 % band, error by lead time,
  interval coverage by lead time, daily MAE per origin, skill vs naive, training
  loss, and accuracy across runs.

## Fine-tuning note

Chronos-3 has no official fine-tuning script yet ("coming soon" in the upstream
repo), but `Chronos3Model.forward` returns its own quantile loss when given
`future_target`. `src/psetsf/train.py` therefore trains every weight with a plain
PyTorch loop (AdamW, warmup + cosine, gradient clipping, chronological
validation split, best-checkpoint restore) on `[context | horizon]` windows.

On an 8-core CPU, `tiny` (25M) trains in minutes; `base` (473M) and `large`
(1.5B) are meant for a GPU (`--device cuda`).

## Layout

```
src/psetsf/api.py     PSE API client (OData paging)
src/psetsf/data.py    series catalog, cache, panel/baseline builders
src/psetsf/train.py   Chronos-3 full fine-tuning loop
src/psetsf/bench.py   forecasters, rolling-origin backtest, metrics
src/psetsf/report.py  charts + reports/index.html + reports/README.md
src/psetsf/upload.py  Hugging Face Hub push with a generated model card
tests/                offline tests (no network, no model downloads)
```

## Development

```sh
uv run pytest -q
uv run ruff check .
```
