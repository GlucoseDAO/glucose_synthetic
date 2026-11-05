"""A fresh history-only intervention protocol, independent of model architecture.

Predictors receive only (N, 288, 4) histories in physical units and return
(N, 24) glucose forecasts in mg/dL. No future data is accepted by this interface.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

Predictor = Callable[[np.ndarray], np.ndarray]
CHANNELS = ("glucose", "basal", "bolus", "carbs")
ROUTES = {"carbs_at_origin": (3, -1, 1), "carbs_30min_before": (3, -7, 1),
          "bolus_at_origin": (2, -1, -1), "bolus_30min_before": (2, -7, -1)}


def validate_windows(history: np.ndarray, truth: np.ndarray, subjects: np.ndarray) -> None:
    if history.ndim != 3 or history.shape[1:] != (288, 4) or len(history) == 0:
        raise ValueError("History must be nonempty (N, 288, 4), with no future rows")
    if truth.shape != (len(history), 24) or subjects.shape != (len(history),):
        raise ValueError("Truth/subject arrays must align with all history origins")
    if not np.isfinite(history[:, -1, 0]).all() or (history[:, -1, 0] <= 0).any():
        raise ValueError("Every origin needs observed positive glucose")
    scored = truth[:, [5, 11, 17, 23]]
    if not np.isfinite(scored).all() or (scored <= 0).any():
        raise ValueError("Every origin needs positive targets at all four horizons")


def _predict(predict: Predictor, history: np.ndarray) -> np.ndarray:
    # The predictor cannot mutate the next intervention's base inputs.
    value = np.asarray(predict(history.copy()), dtype=np.float64)
    if value.shape != (len(history), 24) or not np.isfinite(value).all():
        raise ValueError("Predictor must return finite (N, 24) glucose forecasts")
    return value


def bootstrap_difference(left: np.ndarray, right: np.ndarray, subjects: np.ndarray,
                         repeats: int = 2000, seed: int = 42) -> dict[str, Any]:
    """Paired right-minus-left difference, resampling whole people with replacement.

    The estimand is an origin-weighted mean. All windows of a sampled person are
    retained, including repeated copies when that person is sampled more than once.
    """
    if left.shape != right.shape or left.shape != subjects.shape or not len(left):
        raise ValueError("Paired one-dimensional arrays and subject keys must align")
    if not np.isfinite(left).all() or not np.isfinite(right).all() or repeats < 1:
        raise ValueError("Finite paired measurements and positive repeats required")
    people, inverse = np.unique(subjects.astype(str), return_inverse=True)
    difference = right - left
    sums = np.bincount(inverse, weights=difference)
    counts = np.bincount(inverse)
    out: dict[str, Any] = {"right_minus_left": float(difference.mean()), "people": len(people),
                           "estimand": "origin-weighted paired mean"}
    if len(people) < 2:
        return out | {"ci95": None, "note": "One person cannot support a between-person interval"}
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(people), size=(repeats, len(people)))
    draws = sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1)
    return out | {"ci95": np.quantile(draws, [0.025, 0.975]).tolist(), "seed": seed, "repeats": repeats}


def evaluate(predict: Predictor, history: np.ndarray, truth: np.ndarray,
             subjects: np.ndarray) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    validate_windows(history, truth, subjects)
    base = _predict(predict, history)
    steps = [5, 11, 17, 23]
    error = np.abs(base[:, steps] - truth[:, steps])
    per_origin_mard = (100 * error / truth[:, steps]).mean(axis=1)
    arrays = {"base": base.astype(np.float32), "truth": truth, "subjects": subjects.astype(str),
              "per_origin_mard": per_origin_mard}
    result: dict[str, Any] = {
        "protocol": "strict past-only; 288-step history; state reset at every origin",
        "origins": len(history), "people": len(np.unique(subjects)),
        "mard": float(per_origin_mard.mean()), "mae_mgdl": float(error.mean()),
        "mard_by_horizon": dict(zip((30, 60, 90, 120), (100 * error / truth[:, steps]).mean(axis=0).tolist())),
        "routes": {},
    }
    for name, (channel, at, sign) in ROUTES.items():
        deltas = []
        for equivalent in (30, 60, 90):
            changed = history.copy()
            amount = equivalent if channel == 3 else equivalent / 10
            changed[:, at, channel] = np.nan_to_num(changed[:, at, channel]) + amount
            delta = _predict(predict, changed) - base
            arrays[f"delta__{name}__{equivalent}"] = delta.astype(np.float32)
            deltas.append(delta)
        middle = deltas[1]
        correct = sign * middle[:, 23] > 0
        means = [float(d[:, 23].mean()) for d in deltas]
        result["routes"][name] = {
            "sign": bool(sign * means[1] > 0 and correct.mean() >= 0.8
                         and (sign < 0 or middle[:, 11].mean() > 0)),
            "dose": bool(np.all(np.diff(sign * np.array(means)) > 0)),
            "share_right_sign_120min": float(correct.mean()),
            "mean_change_120min_mgdl": means[1], "mean_curve_mgdl": middle.mean(axis=0).tolist(),
        }
    paired = history.copy()
    paired[:, -1, 3] = np.nan_to_num(paired[:, -1, 3]) + 60
    paired[:, -1, 2] = np.nan_to_num(paired[:, -1, 2]) + 6
    delta = _predict(predict, paired) - base
    arrays["delta__meal_and_bolus"] = delta.astype(np.float32)
    result["meal_bolus_offset"] = bool(abs(delta[:, 23].mean()) < abs(
        result["routes"]["carbs_at_origin"]["mean_change_120min_mgdl"]))
    return result, arrays
