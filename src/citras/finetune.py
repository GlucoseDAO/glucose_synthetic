"""Fine-tune CITRAS-FM on MetaboNet, starting from the released weights.

Not a reimplementation and not a from-scratch train: the pretrained 7.2 M
checkpoint is the initialisation, and MetaboNet supplies the gradient. At this
size a full fine-tune is cheaper than arguing about which layers to freeze, so
that is the default; ``--freeze-backbone`` exists for the ablation.

Upstream drives its own example with PyTorch Lightning, which ``14df0fe``
removed from this project's dependencies. The loop below is ours and uses only
``torch`` plus upstream's ``quantile_loss``.

**The model is scale-free** -- it normalises its own context -- so windows are
fed as raw mg/dL. The shared window dataset applies MinMax scaling by default,
so this module installs identity scalers rather than silently training the model
on [0, 1] values it would then never see at inference.
"""
from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import typer
from torch.utils.data import DataLoader

from citras.adapt import (
    CITRAS_HEAD_PREFIXES as CITRAS_HEAD_PREFIXES,
    CITRAS_LORA_TARGETS as CITRAS_LORA_TARGETS,
    trainable_parameter_names as trainable_parameter_names,
)
from citras.predictor import (
    CITRAS_CONTEXT_STEPS,
    COVARIATE_CHANNELS,
    DEFAULT_CITRAS_MODEL,
    DEFAULT_CITRAS_REVISION,
    TARGET_CHANNEL,
    load_citras_model,
)
from common.data.columns import SUGAR_ONE_CHANNELS
from metabonet.results import portable_meta, train_data_provenance

EchoFn = Callable[[str], None]


@dataclass(frozen=True)
class FinetuneStats:
    epochs_run: int
    steps_run: int
    best_step: int
    best_epoch: int
    best_val_loss: float
    train_windows: int
    val_windows: int
    seconds: float
    covariates: bool
    base_model: str
    base_revision: str | None


def identity_scalers(channels: Sequence[str]) -> dict[str, Any]:
    """MinMaxScalers whose ``transform`` is the identity.

    Fitting on ``[[0], [1]]`` gives ``scale_ = 1`` and ``min_ = 0``, so raw
    mg/dL passes through the shared dataset untouched.
    """
    from sklearn.preprocessing import MinMaxScaler

    out: dict[str, Any] = {}
    for channel in channels:
        scaler = MinMaxScaler()
        scaler.fit(np.array([[0.0], [1.0]]))
        out[channel] = scaler
    return out


def _batch_to_inputs(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    covariates: bool,
    horizon: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(x, y)`` from the window dataset -> the model's ``forward`` contract.

    ``feat`` (known-future) is always empty: treatment spanning the horizon
    would leak the future bolus, exactly as in the zero-shot adapter.
    """
    x = x.to(device, non_blocking=True).float()
    y = y.to(device, non_blocking=True).float()
    batch, steps, _ = x.shape
    target = x[:, :, TARGET_CHANNEL : TARGET_CHANNEL + 1]
    past_feat = (
        x[:, :, list(COVARIATE_CHANNELS)]
        if covariates
        else torch.empty(batch, steps, 0, device=device)
    )
    feat = torch.empty(batch, steps + horizon, 0, device=device)
    target_gt = y[:, :horizon].unsqueeze(-1)
    return target, past_feat, feat, target_gt


#: Horizon steps we report MARD at, on the 5-minute grid: 60 and 120 minutes.
#: These are the competition's endpoints, so they are the numbers worth watching
#: during a run -- quantile loss going down is not the same claim.
REPORT_STEPS: tuple[int, ...] = (12, 24)


def _median_index(model: Any) -> int:
    quantiles = list(model.quantiles)
    return quantiles.index(0.5) if 0.5 in quantiles else len(quantiles) // 2


def mard(pred: np.ndarray, true: np.ndarray) -> float:
    """Mean absolute relative difference, in percent, over finite positive truth."""
    ok = np.isfinite(pred) & np.isfinite(true) & (true > 0)
    if not ok.any():
        return float("nan")
    return float(np.mean(np.abs(pred[ok] - true[ok]) / true[ok]) * 100.0)


@torch.no_grad()
def evaluate(
    model: Any,
    loader: DataLoader,
    *,
    covariates: bool,
    horizon: int,
    device: torch.device,
    quantile_loss: Callable,
    use_amp: bool,
    max_batches: int | None = None,
) -> dict[str, float]:
    """Validation quantile loss plus MARD at each reported endpoint.

    ``max_batches`` bounds the cost: with 2.1M validation windows a full pass
    per checkpoint would dominate the run, and a few hundred thousand windows
    already pins MARD to well inside a hundredth of a percent.
    """
    was_training = model.training
    model.eval()
    med = _median_index(model)
    total, seen, batches = 0.0, 0, 0
    preds: list[np.ndarray] = []
    trues: list[np.ndarray] = []
    autocast = torch.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=use_amp
    )
    for x, y in loader:
        target, past_feat, feat, target_gt = _batch_to_inputs(
            x, y, covariates=covariates, horizon=horizon, device=device
        )
        with autocast:
            _dec_out, pred = model(target, past_feat, feat)
        pred = pred[:, :horizon].float()
        total += float(quantile_loss(pred, target_gt, model.quantiles)) * int(
            target.shape[0]
        )
        seen += int(target.shape[0])
        preds.append(pred[..., 0, med].cpu().numpy())
        trues.append(target_gt[..., 0].cpu().numpy())
        batches += 1
        if max_batches is not None and batches >= max_batches:
            break
    model.train(was_training)

    out = {"loss": total / max(seen, 1), "windows": float(seen)}
    if preds:
        p = np.concatenate(preds, axis=0)
        t = np.concatenate(trues, axis=0)
        for step in REPORT_STEPS:
            if step <= p.shape[1]:
                out[f"mard_{step * 5}"] = mard(p[:, step - 1], t[:, step - 1])
    return out


def run_finetune(
    *,
    train_path: Path,
    out_dir: Path,
    model_id: str = DEFAULT_CITRAS_MODEL,
    revision: str | None = DEFAULT_CITRAS_REVISION,
    cache_dir: Path | None = None,
    covariates: bool = False,
    context_steps: int = CITRAS_CONTEXT_STEPS,
    horizon: int = 24,
    epochs: int = 6,
    batch_size: int = 128,
    lr: float = 1e-4,
    weight_decay: float = 1e-2,
    grad_clip: float = 1.0,
    patience: int = 3,
    eval_every: int = 2000,
    eval_batches: int = 200,
    log_every: int = 200,
    fraction: float = 1.0,
    window_stride: int = 6,
    val_fraction: float = 0.1,
    holdout: float = 0.0,
    seed: int = 42,
    device: str = "auto",
    num_workers: int = 4,
    precision: str = "bf16",
    freeze_backbone: bool = False,
    sources: list[str] | None = None,
    echo: EchoFn | None = typer.echo,
) -> tuple[Path, FinetuneStats]:
    """Fine-tune from the released weights and write a loadable run directory."""
    from citras_fm import quantile_loss

    from common.data.multichannel import MultichannelWindowDataset
    from common.evaluation.device import resolve_torch_device
    from common.paths import resolve_project_path
    from metabonet.train import load_canonical_splits

    def say(message: str) -> None:
        if echo is not None:
            echo(message)

    torch.manual_seed(seed)
    np.random.seed(seed)

    train_path = resolve_project_path(train_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df, val_df, _test_df = load_canonical_splits(
        train_path,
        fraction=fraction,
        seed=seed,
        holdout=holdout,
        val_fraction=val_fraction,
        sources=sources,
        echo=echo is not None,
    )

    scalers = identity_scalers(SUGAR_ONE_CHANNELS)
    common = {
        "channels": SUGAR_ONE_CHANNELS,
        "scalers": scalers,
        "fit_scalers": False,
        "window_stride": window_stride,
    }
    train_ds = MultichannelWindowDataset(
        train_df, context_steps, horizon, **common
    )
    val_ds = (
        MultichannelWindowDataset(val_df, context_steps, horizon, **common)
        if not val_df.is_empty()
        else None
    )
    if len(train_ds) == 0:
        raise ValueError(
            f"No training windows (need {context_steps + horizon} rows per series)"
        )

    resolved = resolve_torch_device(device)
    torch_device = torch.device(resolved)
    use_amp = precision == "bf16" and torch_device.type == "cuda"
    if torch_device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    model = load_citras_model(
        model_id, device=resolved, revision=revision, cache_dir=cache_dir
    )
    if freeze_backbone:
        # Leave only the forecast head trainable; the ablation, not the default.
        keep = set(
            trainable_parameter_names(
                [n for n, _ in model.named_parameters()], adapt="frozen"
            )
        )
        for name, param in model.named_parameters():
            param.requires_grad = name in keep
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())

    say(f"Base model   : {model_id}{f'@{revision}' if revision else ''}")
    say(f"Device       : {torch_device} (amp={'bf16' if use_amp else 'off'})")
    say(f"Parameters   : {n_trainable:,} trainable of {n_total:,}")
    say(
        "Covariates   : "
        + (
            "basal, bolus, carbs as PAST-ONLY observed covariates"
            if covariates
            else "none (glucose-only arm)"
        )
    )
    say(
        f"Windows      : {len(train_ds):,} train / "
        f"{0 if val_ds is None else len(val_ds):,} val, "
        f"context {context_steps}, horizon {horizon}"
    )

    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch_device.type == "cuda",
        "drop_last": False,
    }
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = (
        DataLoader(val_ds, shuffle=False, **loader_kwargs) if val_ds else None
    )

    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
    best_val = float("inf")
    best_epoch = -1
    best_step = 0
    bad_evals = 0
    # This loop counts *evaluations* without improvement, not epochs, and it has no
    # `patience > 0` guard: patience 0 stops at the first evaluation that fails to improve,
    # which is the opposite of what the same flag means in the shared, Ultra and GlucoFM
    # loops, where 0 disables early stopping entirely (ledger C11). Anton set the CITRAS
    # protocol to --patience 2 on 2026-09-17; the semantics are left as they are because
    # changing them would alter what every existing p0 CITRAS row describes, the finalist
    # included. Saying it out loud is the fix that costs nobody a re-read.
    say(
        "Early stop: patience=0 in this trainer means the FIRST evaluation without a "
        "validation gain ends the run -- it does not disable early stopping"
        if patience <= 0 else
        f"Early stop: after {patience} evaluations with no validation gain "
        f"(evaluations, not epochs)"
    )
    started = time.perf_counter()
    checkpoint_dir = out_dir / "checkpoint"
    steps_per_epoch = max(1, len(train_ds) // batch_size)
    autocast = torch.autocast(
        device_type=torch_device.type, dtype=torch.bfloat16, enabled=use_amp
    )

    # One epoch here is ~155k steps, so an epoch-granularity checkpoint is no
    # granularity at all: the first signal would arrive hours in, and a run
    # killed before the epoch ends leaves nothing on disk. Evaluate, report and
    # checkpoint on a step interval instead.
    say(f"Steps/epoch  : {steps_per_epoch:,} at batch {batch_size}")
    say(f"Eval every   : {eval_every:,} steps ({eval_batches} val batches)")

    global_step = 0
    running, running_n = 0.0, 0
    last_report = time.perf_counter()
    stop = False
    epoch = 0

    for epoch in range(1, epochs + 1):
        if stop:
            break
        model.train()
        for x, y in train_loader:
            target, past_feat, feat, target_gt = _batch_to_inputs(
                x, y, covariates=covariates, horizon=horizon, device=torch_device
            )
            with autocast:
                _dec_out, pred = model(target, past_feat, feat)
                loss = quantile_loss(
                    pred[:, :horizon].float(), target_gt, model.quantiles
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            global_step += 1
            running += float(loss.detach())
            running_n += 1

            if global_step % log_every == 0:
                now = time.perf_counter()
                rate = log_every / max(now - last_report, 1e-9)
                last_report = now
                remaining = (steps_per_epoch * epochs) - global_step
                say(
                    f"  step {global_step:>7,}/{steps_per_epoch * epochs:,}  "
                    f"ep {epoch}  loss {running / max(running_n, 1):.5f}  "
                    f"{rate:5.1f} step/s  eta {remaining / max(rate, 1e-9) / 3600:4.1f} h"
                )
                running, running_n = 0.0, 0

            if val_loader is not None and global_step % eval_every == 0:
                metrics = evaluate(
                    model,
                    val_loader,
                    covariates=covariates,
                    horizon=horizon,
                    device=torch_device,
                    quantile_loss=quantile_loss,
                    use_amp=use_amp,
                    max_batches=eval_batches,
                )
                improved = metrics["loss"] < best_val
                say(
                    f"  eval step {global_step:>7,}  val {metrics['loss']:.5f}  "
                    + "  ".join(
                        f"MARD@{m}={metrics[f'mard_{m}']:.2f}%"
                        for m in (60, 120)
                        if f"mard_{m}" in metrics
                    )
                    + ("  * saved" if improved else "")
                )
                if improved:
                    best_val, best_epoch, best_step = (
                        metrics["loss"],
                        epoch,
                        global_step,
                    )
                    bad_evals = 0
                    model.save_pretrained(checkpoint_dir)
                else:
                    bad_evals += 1
                    if bad_evals >= patience:
                        say(f"Early stop: no val gain for {patience} evaluations")
                        stop = True
                        break

    if best_epoch < 0:
        # Nothing beat the initial best, or there was no validation split: save
        # what we have rather than leaving the run with no loadable weights.
        model.save_pretrained(checkpoint_dir)
        best_epoch, best_step = epoch, global_step
        say("No evaluation improved; saved the final weights")

    stats = FinetuneStats(
        epochs_run=epoch,
        steps_run=global_step,
        best_step=best_step,
        best_epoch=best_epoch,
        best_val_loss=float(best_val) if val_loader is not None else float("nan"),
        train_windows=len(train_ds),
        val_windows=0 if val_ds is None else len(val_ds),
        seconds=time.perf_counter() - started,
        covariates=covariates,
        base_model=model_id,
        base_revision=revision,
    )
    meta = {
        "model_type": "citras_fm_finetuned",
        "context_steps": context_steps,
        "horizon": horizon,
        "batch_size": batch_size,
        "eval_every": eval_every,
        "eval_batches": eval_batches,
        "lr": lr,
        "weight_decay": weight_decay,
        "window_stride": window_stride,
        "fraction": fraction,
        "seed": seed,
        "freeze_backbone": freeze_backbone,
        "raw_mgdl_inputs": True,
        **asdict(stats),
        **train_data_provenance(train_path),
    }
    (out_dir / "run_meta.json").write_text(json.dumps(portable_meta(meta), indent=2) + "\n")
    say(
        f"Best step {best_step:,} (epoch {best_epoch}, val {best_val:.5f}); "
        f"checkpoint in {checkpoint_dir}"
    )
    say(
        "Score it with: glucose citras zeroshot --model-id "
        f"{checkpoint_dir} --revision ''"
        + (" --covariates" if covariates else "")
    )
    return checkpoint_dir, stats
