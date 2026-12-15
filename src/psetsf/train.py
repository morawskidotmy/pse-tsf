"""Full fine-tuning of Chronos-3 on PSE 15-minute windows.

Chronos-3 ships without an official fine-tuning recipe, but ``Chronos3Model``
exposes its quantile loss through ``forward`` (``future_target``), so a plain
PyTorch loop is enough: every window is ``[context | horizon]`` from one series
(the model applies its own instance normalisation), and the loss is the model's
own pinball loss in normalized units.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.optim import AdamW

PARAMS = {
    "amazon/chronos-3-tiny": 25_000_000,
    "amazon/chronos-3-mini": 46_000_000,
    "amazon/chronos-3-small": 156_000_000,
    "amazon/chronos-3-base": 473_000_000,
    "amazon/chronos-3-large": 1_500_000_000,
}


@dataclass
class TrainConfig:
    model_id: str = "amazon/chronos-3-tiny"
    series: tuple[str, ...] = ("load", "price")
    context_length: int = 672
    horizon: int = 96
    stride: int = 96
    batch_size: int = 8
    steps: int = 400
    lr: float = 5e-5
    weight_decay: float = 0.0
    warmup_steps: int = 20
    grad_clip: float = 1.0
    val_share: float = 0.1
    eval_every: int = 50
    max_val_windows: int = 60
    seed: int = 0
    device: str = "cpu"
    threads: int = 8
    max_windows_per_series: int | None = None
    #: keep the pretrained encoder frozen and adapt only the embedding/frame layers: much less
    #: prone to overfitting a few thousand windows than a full fine-tune.
    freeze_encoder: bool = False
    history: list[dict] = field(default_factory=list)


def build_windows(
    series_map: dict[str, pd.Series],
    *,
    context_length: int,
    horizon: int,
    stride: int,
    end_before: pd.Timestamp | None = None,
    max_windows: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stack ``[context | horizon]`` windows; returns contexts, horizons and their series ids."""
    contexts, horizons, ids = [], [], []
    for key, series in series_map.items():
        values = series.to_numpy(dtype=float)
        index = series.index
        count = 0
        for end in range(context_length, len(values) - horizon + 1, stride):
            if end_before is not None and index[end + horizon - 1] >= end_before:
                break
            window = values[end - context_length : end + horizon]
            if np.isnan(window).any():
                continue
            contexts.append(window[:context_length])
            horizons.append(window[context_length:])
            ids.append(key)
            count += 1
            if max_windows is not None and count >= max_windows:
                break
    if not contexts:
        raise ValueError("no complete training windows; widen the data range or shorten context/horizon")
    return np.stack(contexts), np.stack(horizons), np.array(ids)


def _iter_batches(arrays: tuple[np.ndarray, ...], batch_size: int, *, shuffle: bool = False):
    order = np.random.permutation(len(arrays[0])) if shuffle else np.arange(len(arrays[0]))
    for start in range(0, len(order), batch_size):
        index = order[start : start + batch_size]
        yield tuple(array[index] for array in arrays)


def _loss(model, contexts, targets, horizon_patches: int, device: str) -> torch.Tensor:
    return model(
        context=torch.from_numpy(contexts).to(device),
        num_output_patches=horizon_patches,
        future_target=torch.from_numpy(targets).to(device),
    ).loss


def _validation_loss(
    model,
    contexts: np.ndarray,
    targets: np.ndarray,
    horizon_patches: int,
    device: str,
    batch_size: int,
) -> tuple[float, float]:
    """Quantile loss and median MAE (in the series' own unit) on the validation windows.

    The 103-quantile loss is dominated by the tails, so the checkpoint is chosen on the median
    MAE — the error the report's headline number uses.
    """
    model.eval()
    total, mae_total, count = 0.0, 0.0, 0
    with torch.no_grad():
        for (x, y) in _iter_batches((contexts, targets), batch_size):
            context = torch.from_numpy(x).to(device)
            target = torch.from_numpy(y).to(device)
            out = model(context=context, num_output_patches=horizon_patches, future_target=target)
            total += float(out.loss) * len(x)
            median = out.quantile_preds[:, model.median_index, : target.shape[1]]
            mae_total += float((median - target).abs().mean()) * len(x)
            count += len(x)
    return total / max(count, 1), mae_total / max(count, 1)


def fine_tune(
    config: TrainConfig,
    series_map: dict[str, pd.Series],
    out_dir: Path,
    *,
    end_before: pd.Timestamp | None = None,
    log=print,
) -> dict:
    """Fine-tune every weight of a Chronos-3 checkpoint on the given windows."""
    from chronos import Chronos3Model

    started = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_log = log
    torch.set_num_threads(config.threads)
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    def log(message: str) -> None:  # flush so redirected runs are watchable
        try:
            raw_log(message, flush=True)
        except TypeError:
            raw_log(message)

    contexts, targets, ids = build_windows(
        series_map,
        context_length=config.context_length,
        horizon=config.horizon,
        stride=config.stride,
        end_before=end_before,
        max_windows=config.max_windows_per_series,
    )
    # chronological split: the newest windows are validation, as in live use.
    split = max(1, int(len(contexts) * (1 - config.val_share)))
    train_x, train_y = contexts[:split], targets[:split]
    val_x, val_y = contexts[split:], targets[split:]
    val_x, val_y = val_x[: config.max_val_windows], val_y[: config.max_val_windows]
    log(f"[train] {len(train_x)} train / {len(val_x)} val windows from series {sorted(set(ids))}")

    model = Chronos3Model.from_pretrained(config.model_id, dtype=torch.float32)
    model.to(config.device)
    model.train()
    if config.freeze_encoder:
        model.encoder.requires_grad_(False)
        frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        log(f"[train] encoder frozen: {trainable:,} trainable / {frozen:,} frozen parameters")

    patch = model.chronos_config.output_patch_size
    horizon_patches = int(np.ceil(config.horizon / patch))

    decay, no_decay = [], []
    for _name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (no_decay if param.ndim <= 1 else decay).append(param)
    optimizer = AdamW(
        [{"params": decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=config.lr,
        weight_decay=config.weight_decay,
    )

    def lr_at(step: int) -> float:
        if step <= config.warmup_steps:
            return config.lr * step / max(1, config.warmup_steps)
        progress = (step - config.warmup_steps) / max(1, config.steps - config.warmup_steps)
        return config.lr * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * progress)))

    best_path = out_dir / "best.pt"
    history: list[dict] = []
    # the pretrained checkpoint is the bar to beat: if fine-tuning never improves the validation
    # median MAE, the bench keeps (and reports) the zero-shot weights instead of a degraded model.
    initial_val_loss, initial_val_mae = _validation_loss(
        model, val_x, val_y, horizon_patches, config.device, config.batch_size
    )
    log(f"[train] pretrained val loss {initial_val_loss:.4f} · median MAE {initial_val_mae:.2f}")
    history.append({"step": 0, "loss": float("nan"), "val_loss": initial_val_loss, "val_mae": initial_val_mae})
    best = {"val_loss": initial_val_loss, "val_mae": initial_val_mae, "step": 0, "path": best_path}
    torch.save(model.state_dict(), best_path)
    step = 0
    while step < config.steps:
        for (x, y) in _iter_batches((train_x, train_y), config.batch_size, shuffle=True):
            step += 1
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step)
            loss = _loss(model, x, y, horizon_patches, config.device)
            loss.backward()
            if config.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            train_loss = float(loss.detach())
            history.append({"step": step, "loss": train_loss, "lr": lr_at(step)})
            if step == 1 or step % 25 == 0:
                log(f"[train] step {step}/{config.steps} loss {train_loss:.4f} lr {lr_at(step):.2e}")
            if step % config.eval_every == 0 or step == config.steps:
                val_loss, val_mae = _validation_loss(
                    model, val_x, val_y, horizon_patches, config.device, config.batch_size
                )
                history.append(
                    {
                        "step": step,
                        "loss": train_loss,
                        "val_loss": val_loss,
                        "val_mae": val_mae,
                        "lr": lr_at(step),
                    }
                )
                log(f"[train] step {step} · val loss {val_loss:.4f} · median MAE {val_mae:.2f}")
                if val_mae < best["val_mae"]:
                    best = {"val_loss": val_loss, "val_mae": val_mae, "step": step, "path": best_path}
                    torch.save(model.state_dict(), best_path)
                model.train()
            if step >= config.steps:
                break

    if best["path"] is not None:
        model.load_state_dict(torch.load(best["path"], map_location=config.device))
        Path(best["path"]).unlink(missing_ok=True)
    model.eval()

    model_dir = out_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    model.config.dtype = "float32"
    model.save_pretrained(model_dir)

    runtime = time.time() - started
    summary = {
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(config).items() if k != "history"},
        "train_windows": int(len(train_x)),
        "val_windows": int(len(val_x)),
        "horizon_patches": horizon_patches,
        "initial_val_loss": initial_val_loss,
        "initial_val_mae": initial_val_mae,
        "best_val_loss": best["val_loss"],
        "best_val_mae": best["val_mae"],
        "best_step": best["step"],
        "kept_pretrained": best["step"] == 0,
        "final_train_loss": history[-1]["loss"] if history else None,
        "runtime_s": runtime,
    }
    (out_dir / "training.json").write_text(json.dumps({"summary": summary, "history": history}, indent=2))
    return {"summary": summary, "history": history, "model_dir": str(model_dir)}
