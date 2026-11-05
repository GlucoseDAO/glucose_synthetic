#!/usr/bin/env python3
"""Shared regression metrics for glucose forecasting models."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # the scaler is only ever an annotation here; importing sklearn costs ~1.7 s per process
    from sklearn.preprocessing import MinMaxScaler


def calculate_dts_error_grid(
    pred_glucose: np.ndarray, true_glucose: np.ndarray
) -> dict[str, float]:
    """DTS Error Grid zone percentages (Replica Health / MetaboNet leaderboard).

    Copied from ``glucose-prediction-submission-toolkit/metrics.py`` so local
    scores match the Hugging Face Space. Values are rounded to 2 decimals.
    ``DTS_A_ZONE_PERCENT`` is the competition DTS-A metric (higher is better).
    """
    pred = np.asarray(pred_glucose, dtype=float)
    ref = np.asarray(true_glucose, dtype=float)

    total = len(ref)
    if total == 0:
        return {
            "DTS_A_ZONE_PERCENT": 0.0,
            "DTS_B_ZONE_PERCENT": 0.0,
            "DTS_C_ZONE_PERCENT": 0.0,
            "DTS_D_ZONE_PERCENT": 0.0,
            "DTS_E_ZONE_PERCENT": 0.0,
        }

    b_up = np.where(ref <= 50, 60, (540 / 450) * (ref - 50) + 60)
    c_up = np.where(ref <= 50, 86.5, (513.5 / 297) * (ref - 50) + 86.5)
    d_up = np.where(ref <= 50, 124, (476 / 191) * (ref - 50) + 124)
    e_up = np.where(ref <= 50, 179, (421 / 117) * (ref - 50) + 179)

    b_low = np.where(ref <= 62.5, 0, (430 / 537.5) * (ref - 62.5) + 50)
    c_low = np.where(ref <= 97.5, 0, (257 / 502.5) * (ref - 97.5) + 50)
    d_low = np.where(ref <= 153, 0, (147 / 447) * (ref - 153) + 50)
    e_low = np.where(ref <= 238, 0, (76 / 362) * (ref - 238) + 50)

    zone_a = (pred <= b_up) & (pred >= b_low)
    zone_b = ((pred <= c_up) & (pred > b_up)) | ((pred < b_low) & (pred >= c_low))
    zone_c = ((pred <= d_up) & (pred > c_up)) | ((pred < c_low) & (pred >= d_low))
    zone_d = ((pred <= e_up) & (pred > d_up)) | ((pred < d_low) & (pred >= e_low))
    zone_e = (pred > e_up) | (pred < e_low)

    return {
        "DTS_A_ZONE_PERCENT": round((np.sum(zone_a) / total) * 100, 2),
        "DTS_B_ZONE_PERCENT": round((np.sum(zone_b) / total) * 100, 2),
        "DTS_C_ZONE_PERCENT": round((np.sum(zone_c) / total) * 100, 2),
        "DTS_D_ZONE_PERCENT": round((np.sum(zone_d) / total) * 100, 2),
        "DTS_E_ZONE_PERCENT": round((np.sum(zone_e) / total) * 100, 2),
    }


DTS_ZONES: tuple[str, ...] = ("A", "B", "C", "D", "E")


def dts_zone_labels(pred_glucose: np.ndarray, true_glucose: np.ndarray) -> np.ndarray:
    """Per-pair DTS Error Grid zone (``"A"`` … ``"E"``) as a string array.

    Uses the same zone boundaries as :func:`calculate_dts_error_grid`, so
    ``(labels == "A").mean() * 100`` reproduces ``DTS_A_ZONE_PERCENT`` before
    rounding. Used by the error-analysis slices, which need a zone per row.
    """
    pred = np.asarray(pred_glucose, dtype=float)
    ref = np.asarray(true_glucose, dtype=float)
    b_up = np.where(ref <= 50, 60, (540 / 450) * (ref - 50) + 60)
    c_up = np.where(ref <= 50, 86.5, (513.5 / 297) * (ref - 50) + 86.5)
    d_up = np.where(ref <= 50, 124, (476 / 191) * (ref - 50) + 124)
    e_up = np.where(ref <= 50, 179, (421 / 117) * (ref - 50) + 179)
    b_low = np.where(ref <= 62.5, 0, (430 / 537.5) * (ref - 62.5) + 50)
    c_low = np.where(ref <= 97.5, 0, (257 / 502.5) * (ref - 97.5) + 50)
    d_low = np.where(ref <= 153, 0, (147 / 447) * (ref - 153) + 50)
    e_low = np.where(ref <= 238, 0, (76 / 362) * (ref - 238) + 50)

    labels = np.full(ref.shape, "E", dtype="<U1")
    labels[((pred <= e_up) & (pred > d_up)) | ((pred < d_low) & (pred >= e_low))] = "D"
    labels[((pred <= d_up) & (pred > c_up)) | ((pred < c_low) & (pred >= d_low))] = "C"
    labels[((pred <= c_up) & (pred > b_up)) | ((pred < b_low) & (pred >= c_low))] = "B"
    labels[(pred <= b_up) & (pred >= b_low)] = "A"
    return labels


def dts_a(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Competition DTS-A: percent of points in DTS zone A (higher is better)."""
    return float(calculate_dts_error_grid(y_pred, y_true)["DTS_A_ZONE_PERCENT"])


def calculate_rmse(pred: np.ndarray, true: np.ndarray) -> float:
    """Leaderboard RMSE (mg/dL), rounded to 2 decimals."""
    pred_arr = np.asarray(pred, dtype=float)
    true_arr = np.asarray(true, dtype=float)
    return round(float(np.sqrt(np.mean((pred_arr - true_arr) ** 2))), 2)


def calculate_mard(pred: np.ndarray, true: np.ndarray) -> float:
    """Leaderboard MARD (%), rounded to 2 decimals. Zero references excluded.

    With no non-zero reference there is no MARD to report, so this returns NaN --
    the Space's ``_finalize_scores`` does the same. Returning 0.0 would put an
    unmeasurable submission in the *best* bucket.
    """
    pred_arr = np.asarray(pred, dtype=float)
    true_arr = np.asarray(true, dtype=float)
    valid = true_arr != 0
    if not np.any(valid):
        return float("nan")
    return round(
        float(np.mean(np.abs(pred_arr[valid] - true_arr[valid]) / true_arr[valid]) * 100),
        2,
    )


def mae_rmse_mard(
    y_true: np.ndarray, y_pred: np.ndarray
) -> tuple[float, float, float]:
    """Compute MAE, RMSE, MARD (same formula across all training scripts)."""
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err * err)))
    nonzero = y_true != 0
    if nonzero.any():
        mard = float(np.mean(np.abs(err[nonzero]) / np.abs(y_true[nonzero])) * 100)
    else:
        mard = float("nan")
    return mae, rmse, mard


def per_study_group_breakdown(
    true_arr: np.ndarray,
    pred_arr: np.ndarray,
    scaler_glucose: MinMaxScaler,
    study_groups: list[str],
) -> pl.DataFrame | None:
    """Compute per-study-group MAE/RMSE/MARD breakdown, sorted by MAE.

    Returns None if ``study_groups`` length doesn't match ``true_arr``.
    """
    if len(study_groups) != len(true_arr):
        return None
    groups = np.array(study_groups)
    rows = []
    for g in sorted(set(groups)):
        mask = groups == g
        if not mask.any():
            continue
        tg_inv = scaler_glucose.inverse_transform(true_arr[mask].ravel().reshape(-1, 1)).ravel()
        pg_inv = scaler_glucose.inverse_transform(pred_arr[mask].ravel().reshape(-1, 1)).ravel()
        m, r, md = mae_rmse_mard(tg_inv, pg_inv)
        rows.append({"study_group": g, "n_windows": int(mask.sum()),
                      "mae": m, "rmse": r, "mard": md})
    return pl.DataFrame(rows).sort("mae")


def overall_metrics_to_csv(
    mae: float, rmse: float, mard: float, run_dir: Path, split_name: str
) -> None:
    """Save overall MAE/RMSE/MARD to ``{split_name}_metrics_overall.csv``."""
    pl.DataFrame({"mae": [mae], "rmse": [rmse], "mard": [mard]}).write_csv(
        run_dir / f"{split_name}_metrics_overall.csv"
    )
