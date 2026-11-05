"""Fit a GBM baseline and write the same run directory every family writes.

The shared torch loop is not reusable here -- there is no optimizer, no epoch
and no gradient -- but everything downstream of the loop is. This module
materialises the windows, fits, then reuses ``compute_and_print_metrics`` and
``save_scalers_for_run`` so the run directory is byte-compatible with a
SugarOne one: ``metabonet submit``, ``score``, ``analyze`` and the evaluate
ranking all read it unchanged.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import typer
from torch.utils.data import DataLoader

from common.scalers import save_scalers_for_run
from gbm_baselines.gbm_model import GBMWindowModel
from gbm_baselines.gbm_spec import GBM_SPEC
from sugar_one.train_sugar_one import compute_and_print_metrics
from metabonet.results import portable_meta

DEFAULT_MAX_WINDOWS: int = 1_500_000


def materialize(
    dataset: Any,
    *,
    max_windows: int,
    seed: int,
    batch_size: int = 4096,
    num_workers: int = 0,
    label: str = "train",
    echo: bool = True,
    cap_flag: str = "--gbm-max-windows",
) -> tuple[np.ndarray, np.ndarray]:
    """Stack a window dataset into ``(N, T, C)`` and ``(N, H)`` arrays.

    LightGBM needs the design matrix in memory, so a cap is enforced by
    subsampling window *indices* uniformly. Windows stay whole; only how many
    of them are used changes.

    ``cap_flag`` names the option a reader would have to change to lift the cap.
    The TabPFN family reuses this function, and a message that told its user to
    edit ``--gbm-max-windows`` would be naming a flag that does not apply to the
    run they are looking at.
    """
    n_total = len(dataset)
    if n_total == 0:
        raise ValueError(f"No {label} windows to fit")
    subset: Any = dataset
    if max_windows > 0 and n_total > max_windows:
        rng = np.random.default_rng(seed)
        keep = rng.choice(n_total, size=max_windows, replace=False)
        keep.sort()
        subset = torch.utils.data.Subset(dataset, keep.tolist())
        if echo:
            typer.echo(
                f"  {label}: subsampling {max_windows:,} of {n_total:,} windows "
                f"({cap_flag}, seed {seed})"
            )
    loader = DataLoader(
        subset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for x, y in loader:
        xs.append(x.numpy())
        ys.append(y.numpy())
    x_arr = np.concatenate(xs, axis=0)
    y_arr = np.concatenate(ys, axis=0)
    if echo:
        typer.echo(
            f"  {label}: {x_arr.shape[0]:,} windows x {x_arr.shape[1]} steps "
            f"({x_arr.nbytes / 1e9:.2f} GB)"
        )
    return x_arr, y_arr


def run_train_and_eval(
    train_ds: Any,
    val_ds: Any | None,
    test_ds: Any | None,
    cfg: dict,
    device: torch.device,
    run_name: str,
    out_dir: Path,
    *,
    echo: bool = True,
) -> GBMWindowModel:
    """Fit the boosters, score every split, write the run directory."""
    run_dir = out_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    typer.echo(f"Run directory: {run_dir}")

    save_scalers_for_run(
        run_dir,
        kind=GBM_SPEC.kind,
        scalers=GBM_SPEC.extract_scalers(train_ds),
        provenance={
            "csv": str(cfg.get("csv", "")),
            "split_scheme": cfg.get("split_scheme", "classic"),
            "unique_id": cfg.get("unique_id", "sequence_id"),
            "mode": cfg.get("mode", ""),
            "train_windows": len(train_ds),
        },
    )

    max_windows = int(cfg.get("gbm_max_windows", DEFAULT_MAX_WINDOWS))
    seed = int(cfg.get("seed", 42))
    num_workers = int(cfg.get("num_workers", 0))
    x_train, y_train = materialize(
        train_ds, max_windows=max_windows, seed=seed,
        num_workers=num_workers, label="train", echo=echo,
    )
    eval_set = None
    if val_ds is not None and len(val_ds) > 0:
        # Early stopping needs a held-out split; cap it well below the fit set.
        x_val, y_val = materialize(
            val_ds, max_windows=max(1, max_windows // 10), seed=seed,
            num_workers=num_workers, label="val", echo=echo,
        )
        eval_set = (x_val, y_val)

    model = GBMWindowModel(
        input_steps=int(cfg["input_steps"]),
        horizon=int(cfg["horizon"]),
        feature_names=GBM_SPEC.feature_names,
        gbm_params=dict(cfg.get("gbm_params") or {}),
        predict_delta=bool(cfg.get("gbm_predict_delta", True)),
        seed=seed,
    )
    typer.echo(f"\n{'=' * 60}")
    typer.echo(
        f"Fitting {model.horizon} boosters | {len(model.tabular_names)} features | "
        f"{x_train.shape[0]:,} windows"
    )
    typer.echo(f"{'=' * 60}")
    model.fit(
        x_train, y_train, eval_set=eval_set,
        echo=(lambda msg: typer.echo(msg)) if echo else None,
    )
    typer.echo(f"  Total trees: {model.n_trees:,}")

    # The blob is the checkpoint; its size is what build_model must allocate.
    cfg["gbm_blob_bytes"] = int(model.model_blob.numel())
    cfg["gbm_n_trees"] = int(model.n_trees)
    cfg["gbm_predict_delta"] = model.predict_delta
    cfg["gbm_feature_names"] = list(model.tabular_names)
    cfg["train_samples"] = int(x_train.shape[0])
    cfg["val_samples"] = len(val_ds) if val_ds else 0
    cfg["test_samples"] = len(test_ds) if test_ds else 0
    cfg["start_time"] = datetime.now().isoformat()
    cfg["scalers"] = "scalers.json"
    with open(run_dir / "tuning_meta.json", "w") as f:
        json.dump(portable_meta(cfg), f, indent=2)

    torch.save(model.state_dict(), run_dir / "best_model.pt")
    torch.save(model.state_dict(), run_dir / "last_model.pt")

    del x_train, y_train, eval_set

    for split_name, split_ds in (("val", val_ds), ("test", test_ds)):
        if split_ds is None or len(split_ds) == 0:
            continue
        x_eval, y_eval = materialize(
            split_ds, max_windows=0, seed=seed,
            num_workers=num_workers, label=split_name, echo=False,
        )
        pred = model.predict_numpy(x_eval)
        compute_and_print_metrics(
            y_eval, pred, train_ds.scaler_glucose, split_name, run_dir, split_ds
        )
        del x_eval, y_eval, pred

    with open(run_dir / "config.json", "w") as f:
        json.dump(portable_meta(cfg), f, indent=2)
    return model
