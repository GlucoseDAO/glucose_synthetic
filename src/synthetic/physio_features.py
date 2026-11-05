"""Hand-built features for the cheap benefit check of the model channels (smoke test W41, phase 0).

A gradient-boosted tree answers, in minutes on a few CPU cores, whether the Tidepool-curve channels
carry anything about future glucose beyond what a flexible learner can already pull out of raw
glucose and raw treatment history. Three feature sets are built at each forecast origin:

* ``raw``: glucose at a spread of lags and its recent changes and extremes, plus sums of bolus and
  carbohydrates and mean basal over several look-back windows, and the time since each was last
  logged. This is what a learner with no mathematical model has to work from.
* ``model``: ``raw`` plus the four :mod:`synthetic.physio_channels` channels at several lags. These
  are aligned to the past, which is the form a "no future covariates" forecaster can read.
* ``projection``: ``model`` plus the model's projected glucose movement over the next 30 to 120
  minutes from doses and meals already logged. This is past-derived but is the model's own forecast,
  so it only measures the upper end of what the model could add; it is not offered to CITRAS.

Every feature at origin t reads steps at or before t. The targets are glucose at t + 6, 12, 18 and
24 steps (30, 60, 90 and 120 minutes).
"""
from __future__ import annotations

import numpy as np

from synthetic.physio_channels import CHANNEL_NAMES, PhysioParams, physio_channels, projection_channels

HISTORY = 288
HORIZONS: tuple[int, ...] = (6, 12, 18, 24)
G_LAGS: tuple[int, ...] = (0, 1, 2, 3, 4, 6, 9, 12, 18, 24, 36, 48, 72, 96, 144, 192, 287)
SUM_WINDOWS: tuple[int, ...] = (6, 12, 24, 48, 96)
BASAL_WINDOWS: tuple[int, ...] = (12, 48, 288)
MODEL_LAGS: tuple[int, ...] = (0, 3, 6, 12, 24, 48)

RAW_NAMES: tuple[str, ...] = (
    tuple(f"g_lag{k}" for k in G_LAGS)
    + ("g_d1", "g_d3", "g_d6", "g_d12", "g_mean", "g_std", "g_min", "g_max")
    + tuple(f"bolus_sum{w}" for w in SUM_WINDOWS)
    + tuple(f"carbs_sum{w}" for w in SUM_WINDOWS)
    + tuple(f"basal_mean{w}" for w in BASAL_WINDOWS)
    + ("since_bolus", "since_carbs")
)
MODEL_NAMES: tuple[str, ...] = tuple(f"{c}_lag{k}" for c in CHANNEL_NAMES for k in MODEL_LAGS)
PROJECTION_NAMES: tuple[str, ...] = tuple(
    f"proj_{kind}_h{h}" for kind in ("insulin", "carbs") for h in HORIZONS)


def _window_sums(x: np.ndarray, origins: np.ndarray, window: int) -> np.ndarray:
    c = np.concatenate([[0.0], np.cumsum(x)])
    return c[origins + 1] - c[origins + 1 - window]


def _since_last(event: np.ndarray, origins: np.ndarray) -> np.ndarray:
    idx = np.arange(len(event))
    last = np.maximum.accumulate(np.where(event > 0, idx, -HISTORY))
    return np.minimum(origins - last[origins], HISTORY).astype(np.float64)


def origin_table(
    glucose: np.ndarray,
    observed: np.ndarray,
    basal_uh: np.ndarray,
    bolus_u: np.ndarray,
    carbs_g: np.ndarray,
    *,
    stride: int,
    offset: int = 0,
    params: PhysioParams | None = None,
) -> dict[str, np.ndarray] | None:
    """Features and targets for one gap-free series on a 5-minute grid, or ``None`` if too short.

    ``glucose`` is the forward-filled series the trainer sees and ``observed`` marks the slots that
    held a real reading; an origin needs a real reading at t and at every target step, so a filled
    value is never scored.
    """
    n = len(glucose)
    last = n - 1 - max(HORIZONS)
    if last < HISTORY - 1:
        return None
    origins = np.arange(HISTORY - 1 + offset, last + 1, stride)
    ok = observed[origins].copy()
    for h in HORIZONS:
        ok &= observed[origins + h]
    origins = origins[ok]
    if len(origins) == 0:
        return None
    g = np.asarray(glucose, dtype=np.float64)
    basal = np.nan_to_num(np.asarray(basal_uh, dtype=np.float64))
    bolus = np.nan_to_num(np.asarray(bolus_u, dtype=np.float64))
    carbs = np.nan_to_num(np.asarray(carbs_g, dtype=np.float64))

    lag = g[origins[:, None] - np.array(G_LAGS)[None, :]]
    recent = g[origins[:, None] - np.arange(HISTORY)[None, :]]
    cols = [lag]
    cols.append(np.stack([g[origins] - g[origins - d] for d in (1, 3, 6, 12)], axis=1))
    cols.append(np.stack([recent.mean(1), recent.std(1), recent.min(1), recent.max(1)], axis=1))
    cols.append(np.stack([_window_sums(bolus, origins, w) for w in SUM_WINDOWS], axis=1))
    cols.append(np.stack([_window_sums(carbs, origins, w) for w in SUM_WINDOWS], axis=1))
    cols.append(np.stack([_window_sums(basal, origins, w) / w for w in BASAL_WINDOWS], axis=1))
    cols.append(np.stack([_since_last(bolus, origins), _since_last(carbs, origins)], axis=1))
    raw = np.concatenate(cols, axis=1)

    channels = physio_channels(basal, bolus, carbs, params)
    model = np.stack([channels[c][origins - k] for c in CHANNEL_NAMES for k in MODEL_LAGS], axis=1)
    proj = projection_channels(basal, bolus, carbs, params, HORIZONS)
    projection = np.stack([proj[f"proj_{kind}_h{h}"][origins] for kind in ("insulin", "carbs") for h in HORIZONS], axis=1)
    y = np.stack([g[origins + h] for h in HORIZONS], axis=1)
    return {
        "origins": origins,
        "raw": raw.astype(np.float32),
        "model": model.astype(np.float32),
        "projection": projection.astype(np.float32),
        "y": y.astype(np.float32),
        "g0": g[origins].astype(np.float32),
    }


def feature_sets(table: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The three nested feature matrices, each a superset of the one before."""
    raw, model, projection = table["raw"], table["model"], table["projection"]
    return {
        "raw": raw,
        "model": np.concatenate([raw, model], axis=1),
        "projection": np.concatenate([raw, model, projection], axis=1),
    }
