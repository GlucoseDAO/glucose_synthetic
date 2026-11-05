"""Origin-safe tabular features from a ``(N, T, C)`` window batch.

Every feature is a function of the window alone, so a feature vector is
available exactly when the window is -- the same availability rule the neural
families get for free by consuming the window directly.

Windows arrive MinMax-scaled. That is left alone: MinMax is affine and
monotone, so it moves no split point a tree could find, and the targets are
scaled glucose too, which keeps ``metabonet submit`` inverting one scaler for
every family alike.
"""
from __future__ import annotations

import numpy as np

# Lags, spans and slope windows in 5-minute steps. Capped to the window length
# at build time, so a short lookback silently uses the spans that fit.
LAG_STEPS: tuple[int, ...] = (2, 3, 4, 6, 9, 12, 18, 24, 36, 48)
DIFF_STEPS: tuple[int, ...] = (1, 3, 6, 12, 24)
SPANS: tuple[int, ...] = (3, 6, 12, 24, 48)
SLOPE_SPANS: tuple[int, ...] = (3, 6, 12, 24)
EVENT_SPANS: tuple[int, ...] = (6, 12, 24, 48)

_GLU, _BASAL, _BOLUS, _CARB = 0, 1, 2, 3


def _fit(spans: tuple[int, ...], n_steps: int) -> tuple[int, ...]:
    return tuple(s for s in spans if s <= n_steps)


def _fit_diff(n_steps: int) -> tuple[int, ...]:
    """A diff at lag s reads index -1-s, so it needs one step more than a lag."""
    return tuple(s for s in DIFF_STEPS if 1 + s <= n_steps)


def _slope(window: np.ndarray) -> np.ndarray:
    """OLS slope per step over the last axis of ``(N, k)``."""
    k = window.shape[1]
    t = np.arange(k, dtype=np.float32)
    t -= t.mean()
    denom = float((t * t).sum())
    return (window * t).sum(axis=1) / denom


def _steps_since_nonzero(channel: np.ndarray) -> np.ndarray:
    """Steps back to the most recent non-zero entry; window length if none.

    Events are zero-filled by the loader, so "non-zero" means "logged".
    """
    n, t = channel.shape
    nonzero = channel > 0
    # Index of the last True per row, via a reversed argmax on the flipped view.
    flipped = nonzero[:, ::-1]
    any_event = flipped.any(axis=1)
    first = flipped.argmax(axis=1).astype(np.float32)
    return np.where(any_event, first, np.float32(t))


def feature_names(n_steps: int) -> list[str]:
    """Column names matching :func:`build_features`, in the same order."""
    names = ["glucose_last"]
    names += [f"glucose_lag_{s}" for s in _fit(LAG_STEPS, n_steps)]
    names += [f"glucose_diff_{s}" for s in _fit_diff(n_steps)]
    for span in _fit(SPANS, n_steps):
        names += [
            f"glucose_mean_{span}",
            f"glucose_std_{span}",
            f"glucose_min_{span}",
            f"glucose_max_{span}",
        ]
    names += [f"glucose_slope_{s}" for s in _fit(SLOPE_SPANS, n_steps)]
    for label, idx in (("bolus", _BOLUS), ("carbs", _CARB)):
        _ = idx
        names += [f"{label}_sum_{s}" for s in _fit(EVENT_SPANS, n_steps)]
        names.append(f"{label}_steps_since")
    names.append("basal_last")
    names += [f"basal_mean_{s}" for s in _fit(EVENT_SPANS, n_steps)]
    return names


def n_features(n_steps: int) -> int:
    return len(feature_names(n_steps))


def build_features(x: np.ndarray) -> np.ndarray:
    """``(N, T, C)`` windows -> ``(N, F)`` float32 feature matrix."""
    if x.ndim != 3:
        raise ValueError(f"Expected (N, T, C) windows, got {x.shape}")
    if x.shape[2] < 4:
        raise ValueError(f"Expected 4 channels (glucose, basal, bolus, carbs), got {x.shape[2]}")
    x = np.asarray(x, dtype=np.float32)
    n_steps = x.shape[1]
    glucose = x[:, :, _GLU]
    basal = x[:, :, _BASAL]
    bolus = x[:, :, _BOLUS]
    carbs = x[:, :, _CARB]

    cols: list[np.ndarray] = [glucose[:, -1]]
    cols += [glucose[:, -s] for s in _fit(LAG_STEPS, n_steps)]
    cols += [glucose[:, -1] - glucose[:, -1 - s] for s in _fit_diff(n_steps)]
    for span in _fit(SPANS, n_steps):
        recent = glucose[:, -span:]
        cols += [recent.mean(axis=1), recent.std(axis=1),
                 recent.min(axis=1), recent.max(axis=1)]
    cols += [_slope(glucose[:, -s:]) for s in _fit(SLOPE_SPANS, n_steps)]
    for channel in (bolus, carbs):
        cols += [channel[:, -s:].sum(axis=1) for s in _fit(EVENT_SPANS, n_steps)]
        cols.append(_steps_since_nonzero(channel))
    cols.append(basal[:, -1])
    cols += [basal[:, -s:].mean(axis=1) for s in _fit(EVENT_SPANS, n_steps)]

    return np.stack(cols, axis=1).astype(np.float32, copy=False)
