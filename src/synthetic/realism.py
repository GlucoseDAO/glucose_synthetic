"""How far a synthetic cohort is from the real one, person by person.

The smoke test pretrains on simulated people only if they look enough like the real ones for what
the forecaster learns to carry over. This module computes a handful of per-person summaries from a
glucose, basal, bolus and carbohydrate series on a 5-minute grid, and compares the distribution of
each across two cohorts. The gate is stated before the numbers are read: the synthetic cohort's
median must fall inside the real cohort's 10th to 90th percentile band for every key metric.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

STEPS_PER_DAY = 288
#: Metrics the gate reads; the rest are reported for context.
KEY_METRICS: tuple[str, ...] = (
    "mean_glucose", "cv", "tir_70_180", "tbr_70", "tar_250", "mean_abs_step", "carbs_per_day", "tdd", "meal_rise",
)
LOWER, UPPER = 10.0, 90.0


def person_metrics(glucose: np.ndarray, basal_uh: np.ndarray, bolus_u: np.ndarray, carbs_g: np.ndarray) -> dict[str, float]:
    """Summaries of one person's series. A quantity the person never logged is NaN, not zero."""
    glucose = np.asarray(glucose, dtype=float)
    seen = glucose[np.isfinite(glucose)]
    if len(seen) < STEPS_PER_DAY:
        return {}
    days = len(glucose) / STEPS_PER_DAY
    out: dict[str, float] = {
        "mean_glucose": float(seen.mean()),
        "cv": float(seen.std() / seen.mean() * 100.0),
        "tir_70_180": float(np.mean((seen >= 70) & (seen <= 180)) * 100.0),
        "tbr_70": float(np.mean(seen < 70) * 100.0),
        "tbr_54": float(np.mean(seen < 54) * 100.0),
        "tar_180": float(np.mean(seen > 180) * 100.0),
        "tar_250": float(np.mean(seen > 250) * 100.0),
        "mean_abs_step": float(np.nanmean(np.abs(np.diff(glucose)))),
    }
    filled = np.where(np.isfinite(glucose), glucose, np.nan)
    a, b = filled[:-12], filled[12:]
    ok = np.isfinite(a) & np.isfinite(b)
    out["autocorr_1h"] = float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 100 else float("nan")

    carbs = np.nan_to_num(np.asarray(carbs_g, dtype=float))
    bolus = np.nan_to_num(np.asarray(bolus_u, dtype=float))
    basal = np.nan_to_num(np.asarray(basal_uh, dtype=float))
    out["carbs_per_day"] = float(carbs.sum() / days) if carbs.sum() > 0 else float("nan")
    insulin = basal.sum() / 12.0 + bolus.sum()
    out["tdd"] = float(insulin / days) if insulin > 0 else float("nan")
    out["basal_share"] = float(basal.sum() / 12.0 / insulin * 100.0) if insulin > 0 else float("nan")
    out["boluses_per_day"] = float((bolus > 0).sum() / days) if bolus.sum() > 0 else float("nan")

    rises = []
    meals = np.flatnonzero(carbs >= 15)
    last = -100
    for i in meals:
        if i - last < 24 or i + 24 > len(glucose) or not np.isfinite(glucose[i]):
            last = i
            continue
        window = glucose[i:i + 25]
        if np.isfinite(window).sum() >= 20:
            rises.append(float(np.nanmax(window) - glucose[i]))
        last = i
    out["meal_rise"] = float(np.median(rises)) if len(rises) >= 5 else float("nan")
    return out


def _band(values: Sequence[float]) -> tuple[float, float, float, float, int]:
    v = np.array([x for x in values if np.isfinite(x)], dtype=float)
    if len(v) == 0:
        return (float("nan"),) * 4 + (0,)
    return (float(np.percentile(v, 10)), float(np.median(v)), float(np.percentile(v, 90)),
            float(np.percentile(v, 75) - np.percentile(v, 25)), len(v))


def compare(real: Sequence[Mapping[str, float]], synthetic: Sequence[Mapping[str, float]]) -> tuple[list[dict], bool]:
    """One row per metric and whether the synthetic median is inside the real 10th to 90th band."""
    names = sorted({k for m in list(real) + list(synthetic) for k in m}, key=lambda k: (k not in KEY_METRICS, k))
    rows: list[dict] = []
    passed = True
    for name in names:
        r_lo, r_med, r_hi, r_iqr, r_n = _band([m.get(name, float("nan")) for m in real])
        s_lo, s_med, s_hi, _, s_n = _band([m.get(name, float("nan")) for m in synthetic])
        inside = bool(np.isfinite(s_med) and np.isfinite(r_lo) and r_lo <= s_med <= r_hi)
        key = name in KEY_METRICS
        if key and not inside:
            passed = False
        rows.append({"metric": name, "key": key, "real_p10": r_lo, "real_median": r_med, "real_p90": r_hi,
                     "real_n": r_n, "synthetic_p10": s_lo, "synthetic_median": s_med, "synthetic_p90": s_hi,
                     "synthetic_n": s_n, "inside": inside,
                     "gap_in_real_iqr": float((s_med - r_med) / r_iqr) if r_iqr and np.isfinite(r_iqr) and r_iqr > 0 else float("nan")})
    return rows, passed


def hourly_profile(glucose: np.ndarray, hours: np.ndarray) -> np.ndarray:
    """Mean glucose by hour of day, 24 values, for comparing daily rhythm across cohorts."""
    out = np.full(24, np.nan)
    for h in range(24):
        sel = (hours == h) & np.isfinite(glucose)
        if sel.sum():
            out[h] = glucose[sel].mean()
    return out


def render_markdown(rows: list[dict], passed: bool) -> str:
    lines = ["| metric | real p10 / median / p90 (people) | synthetic p10 / median / p90 (people) | inside real band |",
             "|---|---|---|---|"]
    for r in rows:
        mark = ("yes" if r["inside"] else "**no**") + (" (gate)" if r["key"] else "")
        lines.append(
            f"| {r['metric']} | {r['real_p10']:.1f} / {r['real_median']:.1f} / {r['real_p90']:.1f} ({r['real_n']}) "
            f"| {r['synthetic_p10']:.1f} / {r['synthetic_median']:.1f} / {r['synthetic_p90']:.1f} ({r['synthetic_n']}) | {mark} |")
    lines.append("")
    lines.append(f"**Realism gate: {'passed' if passed else 'not passed'}.** The gate is the synthetic median "
                 "inside the real 10th to 90th percentile band for every metric marked (gate).")
    return "\n".join(lines)
