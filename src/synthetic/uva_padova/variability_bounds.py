"""Bounds on synthetic-user diversity and on how long one user's series stays informative.

Two questions, answered by simulation rather than by the realism gate:

1. How small a change in one knob still moves the 24-hour windows a forecaster trains on
   by more than another day of the same user would.
2. How many days of one user it takes before a new day is a redraw of a distribution
   the earlier days already cover.

The unit is a non-overlapping day (288 five-minute steps), because that is the history
length the past-only forecaster reads. Writes ``docs/synthetic/VARIABILITY.json``.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from synthetic.generators.uva_padova import (
    Person,
    Tuning,
    _preload_tables,
    jitter_params,
    scale_gut,
    simulate_person,
)
from synthetic.generators.uva_padova import _tables

STEPS = 288
#: Day-level summaries a 24-hour window actually carries into pretraining.
FEATURES = (
    "mean_g",
    "std_g",
    "min_g",
    "max_g",
    "tbr70",
    "tar180",
    "tar250",
    "abs_step",
    "ac_1h",
    "carbs",
    "bolus",
    "basal",
    "n_bolus",
    "n_meals",
)


def midpoint_person(name: str, tuning: Tuning, loop: bool) -> Person:
    """Behaviour at the middle of each v4 range, so a one-knob sweep has a fixed neighbour."""

    def mid(pair: list[float]) -> float:
        return float(0.5 * (pair[0] + pair[1]))

    return Person(
        base_name=name,
        loop=loop,
        basal_factor=mid(tuning.basal_factor),
        carb_count_sigma=mid(tuning.carb_count_sigma),
        miss_bolus_prob=mid(tuning.miss_bolus_prob),
        bolus_delay=mid(tuning.bolus_delay_minutes),
        meal_scale=mid(tuning.meal_scale),
        snack_prob=mid(tuning.snack_prob),
        correction_threshold=mid(tuning.correction_threshold),
        target=mid(tuning.loop_target),
        log_prob=mid(tuning.log_prob),
        dose_factor=mid(tuning.dose_factor),
        autobolus_share=0.0,
    )


def day_features(raw: dict[str, np.ndarray]) -> np.ndarray:
    """One row per complete day. Columns follow ``FEATURES``."""
    n_days = len(raw["cgm"]) // STEPS
    rows = np.zeros((n_days, len(FEATURES)), dtype=float)
    for d in range(n_days):
        sl = slice(d * STEPS, (d + 1) * STEPS)
        g = raw["cgm"][sl].astype(float)
        bolus = raw["bolus_u"][sl]
        carbs = raw["carbs_g"][sl]
        basal = raw["basal_uh"][sl]
        seen = g[np.isfinite(g)]
        a, b = g[:-12], g[12:]
        ok = np.isfinite(a) & np.isfinite(b)
        ac = float(np.corrcoef(a[ok], b[ok])[0, 1]) if int(ok.sum()) > 30 else 0.0
        rows[d] = (
            float(np.nanmean(seen)),
            float(np.nanstd(seen)),
            float(np.nanmin(seen)),
            float(np.nanmax(seen)),
            float(np.mean(seen < 70) * 100.0),
            float(np.mean(seen > 180) * 100.0),
            float(np.mean(seen > 250) * 100.0),
            float(np.nanmean(np.abs(np.diff(g)))),
            ac,
            float(carbs.sum()),
            float(bolus.sum()),
            float(basal.sum() / 12.0),
            float((bolus > 0.05).sum()),
            float((carbs >= 10).sum()),
        )
    return rows


def day_glucose(raw: dict[str, np.ndarray]) -> np.ndarray:
    n_days = len(raw["cgm"]) // STEPS
    return raw["cgm"][: n_days * STEPS].reshape(n_days, STEPS).astype(float)


def _standardize(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    both = np.vstack([a, b])
    mu = both.mean(axis=0)
    sd = both.std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return (a - mu) / sd, (b - mu) / sd, sd


def energy_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Squared energy distance on columns standardized by the pooled sample."""
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    za, zb, _ = _standardize(a, b)
    def mean_norm(x: np.ndarray, y: np.ndarray) -> float:
        # Pairwise Euclidean, blocked so a few hundred days stay cheap.
        total = 0.0
        count = 0
        for i in range(0, len(x), 32):
            block = x[i : i + 32]
            d = np.linalg.norm(block[:, None, :] - y[None, :, :], axis=2)
            total += float(d.sum())
            count += d.size
        return total / count

    return float(2.0 * mean_norm(za, zb) - mean_norm(za, za) - mean_norm(zb, zb))


def novelty_rate(base: np.ndarray, other: np.ndarray) -> float:
    """Share of ``other`` days farther from every base day than a typical base day is from its neighbour.

    0.5 means half the new days would not be mistaken for an ordinary day of the original user.
    """
    zb, zo, _ = _standardize(base, other)
    within = _nn_distances(zb)
    radius = float(np.median(within))
    if radius <= 0:
        return float("nan")
    cross = np.linalg.norm(zo[:, None, :] - zb[None, :, :], axis=2).min(axis=1)
    return float(np.mean(cross > radius))


def _nn_distances(z: np.ndarray) -> np.ndarray:
    d = np.linalg.norm(z[:, None, :] - z[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    return d.min(axis=1)


def cohen_d(base: np.ndarray, other: np.ndarray) -> dict[str, float]:
    """Mean shift of each feature in units of the base user's day-to-day standard deviation."""
    sd = base.std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    shift = (other.mean(axis=0) - base.mean(axis=0)) / sd
    return {name: float(shift[i]) for i, name in enumerate(FEATURES)}


def clock_correlations(days: np.ndarray) -> dict[str, float]:
    """Pearson correlation of clock-aligned glucose between distinct days."""
    # Drop a day that is flat (no variance) so the correlation is defined.
    keep = days.std(axis=1) > 1.0
    g = days[keep]
    if len(g) < 3:
        return {"median_r": float("nan"), "p90_r": float("nan"), "max_r": float("nan"), "mean_template_r2": float("nan")}
    z = (g - g.mean(axis=1, keepdims=True)) / g.std(axis=1, keepdims=True)
    corr = (z @ z.T) / STEPS
    iu = np.triu_indices(len(g), k=1)
    vals = corr[iu]
    template = g.mean(axis=0)
    template = (template - template.mean()) / (template.std() + 1e-9)
    r_template = (z @ template) / STEPS
    return {
        "median_r": float(np.median(vals)),
        "p90_r": float(np.percentile(vals, 90)),
        "max_r": float(np.max(vals)),
        "mean_template_r2": float(np.mean(np.clip(r_template, 0, None) ** 2)),
        "n_days": int(len(g)),
    }


def literal_duplicates(days: np.ndarray, rmse_mg: float = 5.0) -> dict[str, float]:
    """Days whose glucose never differs by more than ``rmse_mg`` are treated as the same trace."""
    n = len(days)
    if n < 2:
        return {"closest_rmse": float("nan"), "pairs_under_5": 0, "pairs_under_10": 0, "pairs": 0}
    closest = np.inf
    under5 = 0
    under10 = 0
    pairs = 0
    for i in range(n):
        diff = days[i + 1 :] - days[i]
        rmse = np.sqrt(np.mean(diff * diff, axis=1))
        if len(rmse) == 0:
            continue
        closest = min(closest, float(rmse.min()))
        under5 += int(np.sum(rmse < 5.0))
        under10 += int(np.sum(rmse < 10.0))
        pairs += len(rmse)
    return {
        "closest_rmse_mgdl": float(closest),
        "pairs_rmse_under_5": under5,
        "pairs_rmse_under_10": under10,
        "pairs": pairs,
        "threshold_mgdl": rmse_mg,
    }


def saturation(features: np.ndarray, holdout: int = 14) -> dict[str, Any]:
    """Energy distance from the first n days to a held-out tail, against the tail's own sampling noise."""
    n = len(features)
    if n <= holdout + 4:
        return {}
    ref = features[-holdout:]
    prefix_end = n - holdout
    # Floor: two halves of the holdout, and a bootstrap of drawing `holdout` days from the prefix
    # once the prefix is long. The floor used for the threshold is the energy distance between
    # the two halves of all days shuffled into equal parts, which is the distance two samples
    # from the same user still have.
    rng = np.random.default_rng(0)
    floors = []
    for _ in range(8):
        perm = rng.permutation(n)
        floors.append(energy_distance(features[perm[:holdout]], features[perm[holdout : 2 * holdout]]))
    floor = float(np.median(floors))
    curve = []
    for length in (2, 3, 5, 7, 10, 14, 21, 28, 35, 42, 49, 56):
        if length > prefix_end:
            break
        dist = energy_distance(features[:length], ref)
        curve.append({"days": length, "energy_to_holdout": dist, "ratio_to_floor": dist / floor if floor > 0 else float("nan")})
    # Smallest length whose distance is within 25% of the same-user floor, and the length that
    # has closed 80% of the gap between 2 days and that floor.
    gap0 = curve[0]["energy_to_holdout"] - floor
    closed80 = None
    within_25 = None
    for row in curve:
        closed = 1.0 - (row["energy_to_holdout"] - floor) / gap0 if gap0 > 0 else 1.0
        row["fraction_of_gap_closed"] = float(closed)
        if closed80 is None and closed >= 0.80:
            closed80 = row["days"]
        if within_25 is None and row["ratio_to_floor"] <= 1.25:
            within_25 = row["days"]
    return {
        "holdout_days": holdout,
        "same_user_floor": floor,
        "days_to_close_80pct_of_gap": closed80,
        "days_within_25pct_of_floor": within_25,
        "curve": curve,
    }


def daily_autocorr(series_of_means: np.ndarray) -> dict[str, float]:
    x = series_of_means - series_of_means.mean()
    var = float(np.dot(x, x))
    if var <= 0 or len(x) < 8:
        return {"lag1": float("nan"), "lag2": float("nan"), "lag7": float("nan")}
    out = {}
    for lag in (1, 2, 7):
        out[f"lag{lag}"] = float(np.dot(x[:-lag], x[lag:]) / var)
    return out


def scale_param(params: pd.Series, key: str, factor: float) -> pd.Series:
    out = params.copy()
    out[key] = float(out[key]) * factor
    if key in ("kmax", "kmin"):
        out["kmax"] = float(params["kmax"]) * factor
        out["kmin"] = float(params["kmin"]) * factor
        if float(out["kmax"]) <= float(out["kmin"]):
            out["kmax"] = float(out["kmin"]) * 1.05
    return out


def _run_job(spec: dict[str, Any]) -> dict[str, Any]:
    """One stay. ``spec`` is plain data so a process pool can ship it."""
    tuning = Tuning(**spec["tuning"])
    patients, quests, _ = _tables()
    name = str(spec["name"])
    row = patients.loc[name]
    if spec.get("jitter_sigma"):
        row = jitter_params(row, np.random.default_rng(int(spec["jitter_seed"])), float(spec["jitter_sigma"]))
    params = scale_gut(row, tuning.gut_scale)
    for key, factor in spec.get("scales", {}).items():
        params = scale_param(params, key, float(factor))
    person = midpoint_person(name, tuning, loop=bool(spec["loop"]))
    if spec.get("overrides"):
        person = replace(person, **spec["overrides"])
    raw = simulate_person(params, quests.loc[name], person, tuning, int(spec["days"]), int(spec["seed"]))
    out: dict[str, Any] = {"id": spec["id"], "features": day_features(raw)}
    if spec.get("glucose"):
        out["glucose"] = day_glucose(raw)
    return out


def _job(
    tuning_dict: dict[str, Any],
    *,
    id_: str,
    name: str,
    loop: bool,
    days: int,
    seed: int,
    glucose: bool = False,
    scales: dict[str, float] | None = None,
    overrides: dict[str, float] | None = None,
    jitter_sigma: float | None = None,
    jitter_seed: int | None = None,
) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "id": id_,
        "tuning": tuning_dict,
        "name": name,
        "loop": loop,
        "days": days,
        "seed": seed,
        "glucose": glucose,
        "scales": scales or {},
        "overrides": overrides or {},
    }
    if jitter_sigma is not None:
        spec["jitter_sigma"] = jitter_sigma
        spec["jitter_seed"] = jitter_seed
    return spec


def _rms_d(effects: dict[str, float]) -> float:
    vals = np.array(list(effects.values()), dtype=float)
    return float(np.sqrt(np.mean(vals * vals)))


def _judge(base_cloud: list[np.ndarray], base_all: np.ndarray, other: np.ndarray, null_rms: float, null_energy: float) -> dict[str, Any]:
    """How far ``other`` sits from the base user, in units of that user's own day-to-day scatter."""
    other = other[1:]
    effects = cohen_d(base_all, other)
    ranked = sorted(effects.items(), key=lambda kv: abs(kv[1]), reverse=True)
    rms = _rms_d(effects)
    dist = float(np.median([energy_distance(chunk, other) for chunk in base_cloud]))
    return {
        "rms_cohen_d": rms,
        "rms_ratio_vs_meal_seed": rms / null_rms if null_rms > 1e-9 else float("nan"),
        "max_abs_cohen_d": float(max(abs(v) for v in effects.values())),
        "energy": dist,
        "energy_ratio_vs_meal_seed": dist / null_energy if null_energy > 1e-9 else float("nan"),
        "novelty_rate": novelty_rate(base_all, other),
        "largest_effects": [{k: round(v, 3)} for k, v in ranked[:3]],
    }


def _summarize_length(label: str, spec: dict[str, Any], feats: np.ndarray, gluc: np.ndarray) -> dict[str, Any]:
    feats_use = feats[1:]
    gluc_use = gluc[1:]
    holdout = 12 if len(feats_use) >= 36 else 8
    return {
        "base_name": spec["name"],
        "loop": spec["loop"],
        "seed": spec["seed"],
        "days_after_warmup": int(len(feats_use)),
        "clock": clock_correlations(gluc_use),
        "literal": literal_duplicates(gluc_use),
        "saturation": saturation(feats_use, holdout=holdout),
        "daily_mean_glucose_autocorr": daily_autocorr(feats_use[:, 0]),
        "odd_even_energy": energy_distance(feats_use[0::2], feats_use[1::2]),
        "label": label,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[3]
    tuning = Tuning.from_json(root / "docs" / "synthetic" / "generator_config_v4.json")
    tuning_dict = tuning.to_json()
    _, _, names = _tables()
    adult = names["adult"][0]
    adult_b = names["adult"][1]
    adolescent = names["adolescent"][0]
    child = names["child"][0]
    who = midpoint_person(adult, tuning, loop=True)
    began = time.perf_counter()
    smoke = len(sys.argv) > 1 and sys.argv[1] == "smoke"
    sweep_days = 2 if smoke else 12
    long_days = 2 if smoke else 49
    anchor_days = 2 if smoke else 21

    jobs: list[dict[str, Any]] = [
        _job(tuning_dict, id_="length:adult_loop", name=adult, loop=True, days=long_days, seed=11, glucose=True),
        _job(tuning_dict, id_="length:adult_mdi", name=adult, loop=False, days=long_days, seed=11, glucose=True),
        _job(tuning_dict, id_="length:adult_other", name=adult_b, loop=True, days=long_days, seed=11, glucose=True),
        _job(tuning_dict, id_="length:adult_other_meals", name=adult, loop=True, days=long_days, seed=29, glucose=True),
        _job(tuning_dict, id_="length:adolescent", name=adolescent, loop=True, days=anchor_days, seed=11, glucose=True),
        _job(tuning_dict, id_="length:child", name=child, loop=True, days=anchor_days, seed=11, glucose=True),
    ]
    if smoke:
        jobs = jobs[:2]
    else:
        for seed in (11, 29, 47):
            jobs.append(_job(tuning_dict, id_=f"base:{seed}", name=adult, loop=True, days=sweep_days, seed=seed))
        for key, factors in (
            ("Vmx", (1.05, 1.10, 1.20, 1.40, 0.80)),
            ("kabs", (1.05, 1.10, 1.20, 1.40, 0.80)),
            ("kmax", (1.05, 1.10, 1.20, 1.40)),
            ("p2u", (1.10, 1.25, 1.50)),
            ("ki", (1.10, 1.25, 1.50)),
            ("ksc", (1.10, 1.25, 1.50)),
        ):
            for factor in factors:
                jobs.append(_job(
                    tuning_dict, id_=f"{key}:x{factor:.2f}", name=adult, loop=True,
                    days=sweep_days, seed=11, scales={key: factor},
                ))
        for sigma in (0.02, 0.05, 0.10, 0.15, 0.25):
            for draw in range(3):
                jobs.append(_job(
                    tuning_dict, id_=f"jitter:{sigma:.2f}:{draw}", name=adult, loop=True,
                    days=sweep_days, seed=11, jitter_sigma=sigma,
                    jitter_seed=1000 + draw * 17 + int(sigma * 1000),
                ))
        behaviour: list[tuple[str, str, dict[str, float]]] = []
        for delta in (0.03, 0.05, 0.10, 0.20):
            behaviour.append(("basal_factor", f"{delta:+.2f}", {"basal_factor": who.basal_factor + delta}))
            behaviour.append(("meal_scale", f"{delta:+.2f}", {"meal_scale": who.meal_scale + delta}))
            behaviour.append(("dose_factor", f"{delta:+.2f}", {"dose_factor": min(who.dose_factor + delta, 1.4)}))
        for delta in (0.05, 0.10, 0.20):
            behaviour.append(("miss_bolus_prob", f"{delta:+.2f}", {"miss_bolus_prob": min(who.miss_bolus_prob + delta, 0.9)}))
            behaviour.append(("log_prob", f"{delta:+.2f}", {"log_prob": min(who.log_prob + delta, 1.0)}))
            behaviour.append(("snack_prob", f"{delta:+.2f}", {"snack_prob": min(who.snack_prob + delta, 0.95)}))
            behaviour.append(("carb_count_sigma", f"{delta:+.2f}", {"carb_count_sigma": who.carb_count_sigma + delta}))
        for minutes in (5.0, 10.0, 20.0, 40.0):
            behaviour.append(("bolus_delay", f"{minutes:+.0f}min", {"bolus_delay": who.bolus_delay + minutes}))
        for mg in (5.0, 10.0, 20.0, 40.0):
            behaviour.append(("target", f"{mg:+.0f}mg/dL", {"target": who.target + mg}))
        for mg in (20.0, 40.0, 80.0):
            behaviour.append(("correction_threshold", f"{mg:+.0f}mg/dL", {"correction_threshold": who.correction_threshold + mg}))
        behaviour.append(("loop", "off", {}))
        for family, label, overrides in behaviour:
            loop = False if family == "loop" else True
            jobs.append(_job(
                tuning_dict, id_=f"{family}:{label}", name=adult, loop=loop,
                days=sweep_days, seed=11, overrides=overrides,
            ))
        jobs.append(_job(
            tuning_dict, id_=f"published:{adult_b}", name=adult_b, loop=True, days=sweep_days, seed=11,
        ))

    print(f"{len(jobs)} stays, smoke={smoke}", flush=True)
    results: dict[str, dict[str, Any]] = {}
    workers = 2 if smoke else 7
    with ProcessPoolExecutor(max_workers=workers, initializer=_preload_tables) as pool:
        pending = {pool.submit(_run_job, spec): spec["id"] for spec in jobs}
        done = 0
        for fut in as_completed(pending):
            done += 1
            payload = fut.result()
            results[payload["id"]] = payload
            if done % 8 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} stays  {time.perf_counter() - began:.0f}s", flush=True)

    if smoke:
        print("smoke ok", sorted(results), flush=True)
        return

    def feats(id_: str) -> np.ndarray:
        return results[id_]["features"]

    length_ids = [j["id"] for j in jobs if j["id"].startswith("length:")]
    length = {
        id_.split(":", 1)[1]: _summarize_length(id_, next(j for j in jobs if j["id"] == id_), feats(id_), results[id_]["glucose"])
        for id_ in length_ids
    }
    for label, row in length.items():
        print(
            f"length {label}: max_r={row['clock']['max_r']:.3f} "
            f"closest_rmse={row['literal']['closest_rmse_mgdl']:.1f} "
            f"lag1={row['daily_mean_glucose_autocorr']['lag1']:.2f} "
            f"days80={row['saturation'].get('days_to_close_80pct_of_gap')}",
            flush=True,
        )

    bank = {label: feats(f"length:{label}")[1:] for label in length}
    anchors_energy = {
        "same_user_two_meal_seeds": energy_distance(bank["adult_loop"], bank["adult_other_meals"]),
        "other_published_adult": energy_distance(bank["adult_loop"], bank["adult_other"]),
        "loop_vs_mdi": energy_distance(bank["adult_loop"], bank["adult_mdi"]),
        "adult_vs_adolescent": energy_distance(bank["adult_loop"][: len(bank["adolescent"])], bank["adolescent"]),
        "adult_vs_child": energy_distance(bank["adult_loop"][: len(bank["child"])], bank["child"]),
    }

    base_cloud = [feats(f"base:{seed}")[1:] for seed in (11, 29, 47)]
    base_all = np.vstack(base_cloud)
    null_effects = []
    null_energies = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        null_effects.append(_rms_d(cohen_d(base_cloud[i], base_cloud[j])))
        null_energies.append(energy_distance(base_cloud[i], base_cloud[j]))
    null_rms = float(np.median(null_effects))
    null_energy = float(np.median(null_energies))
    null_novelty = novelty_rate(np.vstack([base_cloud[0], base_cloud[2]]), base_cloud[1])

    grouped: dict[str, list[dict[str, Any]]] = {}
    for spec in jobs:
        id_ = spec["id"]
        if id_.startswith("length:") or id_.startswith("base:"):
            continue
        family, level = id_.split(":", 1)
        if family == "jitter":
            continue
        row = {"level": level, **_judge(base_cloud, base_all, feats(id_), null_rms, null_energy)}
        grouped.setdefault(family, []).append(row)
        print(
            f"sweep {family} {level}: rms_ratio={row['rms_ratio_vs_meal_seed']:.2f} "
            f"novelty={row['novelty_rate']:.2f} max_d={row['max_abs_cohen_d']:.2f}",
            flush=True,
        )

    for sigma in (0.02, 0.05, 0.10, 0.15, 0.25):
        per = [_judge(base_cloud, base_all, feats(f"jitter:{sigma:.2f}:{draw}"), null_rms, null_energy) for draw in range(3)]
        grouped.setdefault("jitter_sigma", []).append({
            "level": f"sigma={sigma:.2f}",
            "rms_cohen_d": float(np.median([p["rms_cohen_d"] for p in per])),
            "rms_ratio_vs_meal_seed": float(np.median([p["rms_ratio_vs_meal_seed"] for p in per])),
            "max_abs_cohen_d": float(np.median([p["max_abs_cohen_d"] for p in per])),
            "energy": float(np.median([p["energy"] for p in per])),
            "energy_ratio_vs_meal_seed": float(np.median([p["energy_ratio_vs_meal_seed"] for p in per])),
            "novelty_rate": float(np.median([p["novelty_rate"] for p in per])),
            "largest_effects": per[0]["largest_effects"],
            "draws": 3,
        })
        last = grouped["jitter_sigma"][-1]
        print(f"sweep jitter {sigma:.2f}: rms_ratio={last['rms_ratio_vs_meal_seed']:.2f} novelty={last['novelty_rate']:.2f}", flush=True)

    def first_useful(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
        """First level, in sweep order, whose mean shift beats a fresh meal seed of the same user."""
        for row in rows:
            if row["rms_ratio_vs_meal_seed"] >= 1.5 or row["novelty_rate"] >= max(0.5, null_novelty + 0.15):
                return {"level": row["level"], "rms_ratio_vs_meal_seed": row["rms_ratio_vs_meal_seed"],
                        "novelty_rate": row["novelty_rate"], "max_abs_cohen_d": row["max_abs_cohen_d"],
                        "largest_effects": row["largest_effects"]}
        return None

    # Person vs day on the long runs that are different bodies, not a second meal seed.
    distinct = ["adult_loop", "adult_mdi", "adult_other", "adolescent", "child"]
    blocks = [bank[name] for name in distinct]
    m = min(len(b) for b in blocks)
    stacked = np.stack([b[:m] for b in blocks], axis=0)
    grand = stacked.mean(axis=(0, 1))
    person_mean = stacked.mean(axis=1)
    between = float(((person_mean - grand) ** 2).mean())
    within = float(((stacked - person_mean[:, None, :]) ** 2).mean())

    report = {
        "tuning": "docs/synthetic/generator_config_v4.json",
        "base_patient": adult,
        "midpoint_behaviour": {
            "basal_factor": who.basal_factor,
            "carb_count_sigma": who.carb_count_sigma,
            "miss_bolus_prob": who.miss_bolus_prob,
            "bolus_delay_min": who.bolus_delay,
            "meal_scale": who.meal_scale,
            "snack_prob": who.snack_prob,
            "correction_threshold": who.correction_threshold,
            "target": who.target,
            "log_prob": who.log_prob,
            "dose_factor": who.dose_factor,
            "loop": True,
        },
        "window": "non-overlapping 24h, first day dropped (fasting start)",
        "sweep_days_including_warmup": sweep_days,
        "null": "same published patient and same midpoint behaviour, a different meal seed",
        "null_rms_cohen_d": null_rms,
        "null_energy": null_energy,
        "null_novelty_rate": null_novelty,
        "useful_user_rule": "rms Cohen d at least 1.5 times the meal-seed null, or novelty at least 0.15 above that null",
        "seconds": round(time.perf_counter() - began, 1),
        "anchors_energy_on_long_runs": anchors_energy,
        "icc_person_vs_day": between / (between + within) if (between + within) > 0 else float("nan"),
        "icc_people": distinct,
        "icc_days": m,
        "length": length,
        "thresholds": {
            family: {"first_useful": first_useful(rows), "levels": rows}
            for family, rows in grouped.items()
        },
    }
    out = root / "docs" / "synthetic" / "VARIABILITY.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"wrote {out} in {report['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
