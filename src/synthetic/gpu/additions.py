#!/usr/bin/env python3
"""Measure additions beyond the original UVA/Padova model, each on and off, on the same simulated people.

``docs/synthetic/ADDITIONS.md`` is the justification ledger: every addition is kept only with measures. This script
runs one population (same seed, same people, same meals and sensor noise) under each variant of the behaviour
settings and reports, for each:

- the realism gate of ``synthetic realism`` (``synthetic.realism``): per-person summaries of glucose, insulin and
  carbohydrate against the real reference, the manifest's ``fit`` people of MetaboNet read exactly as the realism
  command reads them (``synthetic.ops``); the simulated record is what a real one shows, the sensor reading, the
  insulin delivered split into boluses and basal, and the carbohydrate the person logged;
- a statistic aimed at each addition, computed by the same function on the real and the simulated records:
  - after a bolus of 1 U or more with no carbohydrate logged from one hour before to three hours after and no other
    bolus of 0.5 U or more from two hours before to three hours after, starting at 150 mg/dL or more, the minutes to
    half the drop and to the nadir within three hours (``correction_response``);
  - after glucose first falls below 70 mg/dL (30 minutes at or above 70 before), the minutes until it is back to 70
    and to 80 (censored at 180), and the reading 30 and 60 minutes on and the highest within two hours
    (``low_recovery``).

The real records sit on a five-minute grid with gaps; each person's series is laid on a full grid (missing readings
NaN) before the aimed statistics, so a gap never shortens a measured time.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from synthetic.gpu import check as LC
from synthetic.gpu import generator_behaviour as BT
from synthetic.gpu import life as BL

OFF = {"insulin_types": False, "rescue_gut": False, "insulin_action": False}
VARIANTS = {
    "original": OFF,
    "insulin_types": {**OFF, "insulin_types": True},
    "rescue_gut": {**OFF, "rescue_gut": True},
    "both": {**OFF, "insulin_types": True, "rescue_gut": True},
}


def _window_ok(w, share=0.8):
    return np.isfinite(w).mean() >= share


def correction_response(g, bolus, carbs, basal=None, basal_tol=0.05):
    """[minutes to half the drop, minutes to the nadir, drop per unit, rise before (mg/dL a minute over the 30
    minutes before)] for each isolated correction bolus. With ``basal`` (U/h per step), only windows whose basal stays
    within ``basal_tol`` U/h from two hours before to three hours after count, so nothing but the bolus changed the
    insulin."""
    g = np.asarray(g, dtype=float)
    bolus, carbs = np.nan_to_num(np.asarray(bolus, dtype=float)), np.nan_to_num(np.asarray(carbs, dtype=float))
    n, out = len(g), []
    if carbs.sum() <= 0:            # a record with no carbohydrate logged at all cannot say which boluses had none
        return out
    for i in np.flatnonzero(bolus >= 1.0):
        if i < 24 or i + 37 > n or not np.isfinite(g[i]) or g[i] < 150:
            continue
        if carbs[i - 12: i + 37].sum() > 0:
            continue
        near = bolus[i - 24: i + 37].copy()
        near[24] = 0.0
        if (near >= 0.5).any():
            continue
        if basal is not None:
            b = np.asarray(basal[i - 24: i + 37], dtype=float)
            if not np.isfinite(b).all() or b.max() - b.min() > basal_tol:
                continue
        w = g[i: i + 37]
        if not _window_ok(w):
            continue
        k = int(np.nanargmin(w))
        drop = g[i] - w[k]
        if drop < 20:
            continue
        half = int(np.argmax(np.nan_to_num(w, nan=np.inf) <= g[i] - drop / 2))
        rise = (g[i] - g[i - 6]) / 30.0 if np.isfinite(g[i - 6]) else np.nan
        out.append((half * 5.0, k * 5.0, drop / bolus[i], rise))
    return out


def low_recovery(g):
    """[minutes back to 70, minutes back to 80, glucose at 30 and 60 min, highest within 2 h] per first low."""
    g = np.asarray(g, dtype=float)
    n, out = len(g), []
    below = np.flatnonzero(np.isfinite(g) & (g < 70))
    for i in below:
        if i < 6 or i + 37 > n:
            continue
        before = g[i - 6: i]
        if not (np.isfinite(before).all() and (before >= 70).all()):
            continue
        w = g[i: i + 37]
        if not _window_ok(w):
            continue
        filled = np.nan_to_num(w, nan=-np.inf)
        t70 = np.argmax(filled >= 70) * 5.0 if (filled >= 70).any() else 180.0
        t80 = np.argmax(filled >= 80) * 5.0 if (filled >= 80).any() else 180.0
        out.append((t70, t80, w[6], w[12], float(np.nanmax(w[:25]))))
    return out


def bound_blocks(g, days=14):
    """[touched] for each whole block of ``days`` with 80 % of readings: 1 if the sensor read 40 or less or 400 or
    more in it."""
    n, out = days * 288, []
    for s in range(0, len(g) - n + 1, n):
        w = g[s: s + n]
        if _window_ok(w):
            out.append((float(np.nanmin(w) <= 40 or np.nanmax(w) >= 400),))
    return out


def rises(g, carbs):
    """[1 if carbohydrate was logged from 45 minutes before to 15 after, else 0] for each meal-like rise: glucose up 40
    mg/dL or more within an hour from a local low of 80 or more, rises at least two hours apart. A record that logs
    no carbohydrate at all is left out. The share with carbohydrate logged bounds how often meals go unlogged."""
    g = np.asarray(g, dtype=float)
    carbs = np.nan_to_num(np.asarray(carbs, dtype=float))
    if carbs.sum() <= 0 or len(g) < 40:
        return []
    with np.errstate(invalid="ignore"):
        cand = np.flatnonzero((g[12:] - g[:-12] >= 40) & (g[:-12] >= 80))
    out, nxt = [], -1
    for i in cand:
        if i < nxt or i < 3 or i + 4 > len(g):
            continue
        if g[i] <= np.nanmin(g[i - 3: i + 4]):
            out.append((float(carbs[max(i - 9, 0): i + 4].sum() > 0),))
            nxt = i + 24
    return out


def meal_response(g, bolus, carbs):
    """[minutes to the peak within 5 h, late rise: mean glucose 4 to 5 h on minus glucose 2 h on] for each logged
    meal of 20 g or more with no other carbohydrate logged from an hour before to 5 hours after, and no bolus of
    0.5 U or more from 30 minutes to 5 hours after it (the meal bolus itself is allowed)."""
    g = np.asarray(g, dtype=float)
    bolus, carbs = np.nan_to_num(np.asarray(bolus, dtype=float)), np.nan_to_num(np.asarray(carbs, dtype=float))
    n, out = len(g), []
    for i in np.flatnonzero(carbs >= 20):
        if i < 12 or i + 61 > n or not np.isfinite(g[i]):
            continue
        if carbs[i - 12: i].sum() > 0 or carbs[i + 1: i + 61].sum() > 0 or (bolus[i + 6: i + 61] >= 0.5).any():
            continue
        w = g[i: i + 61]
        if not _window_ok(w) or not np.isfinite(w[24]):
            continue
        out.append((float(np.nanargmax(w)) * 5.0, float(np.nanmean(w[48:61]) - w[24])))
    return out


def low_carb_days(carbs):
    """[1 if under 130 g] for each whole day with any carbohydrate logged."""
    c = np.nan_to_num(np.asarray(carbs, dtype=float))
    d = c[: len(c) // 288 * 288].reshape(-1, 288).sum(1)
    return [(float(x < 130),) for x in d if x > 0]


MEAL = ("peak_min", "late_rise")


CORRECTION = ("half_drop_min", "nadir_min", "drop_per_unit", "rise_before")
LOW = ("back_to_70_min", "back_to_80_min", "glucose_30_min", "glucose_60_min", "highest_2h")


def summarise_events(per_person: list[list[tuple]], names) -> dict:
    """Pooled median and quartiles over events, and the median over people of each person's median (people with
    three events or more), so a few people with long records do not decide the answer."""
    pooled = np.array([e for evs in per_person for e in evs], dtype=float).reshape(-1, len(names))
    people = [np.nanmedian(np.array(evs, dtype=float), 0) for evs in per_person if len(evs) >= 3]
    people = np.array(people).reshape(-1, len(names))
    res = {"events": int(len(pooled)), "people_with_events": int(sum(len(e) > 0 for e in per_person)),
           "people_with_3": int(len(people))}
    for j, name in enumerate(names):
        col = pooled[:, j]
        res[name] = {"pooled_p25_median_p75": [round(float(np.nanpercentile(col, q)), 1) for q in (25, 50, 75)]
                     if len(col) else None,
                     "median_of_people": round(float(np.nanmedian(people[:, j])), 1) if len(people) else None,
                     "people_p10_p25_p75_p90": [round(float(np.nanpercentile(people[:, j], q)), 1)
                                                for q in (10, 25, 75, 90)] if len(people) else None}
    return res


def logging_events(bolus, carbs, bolus_min=1.0, window=12):
    """Signed five-minute offsets, carb entry minus bolus, from each carb entry to the nearest bolus of ``bolus_min``
    units or more within ``window`` steps (NaN where none), and for each such bolus whether a carb entry is within the
    window. A record with no carbohydrate logged at all gives nothing (its carbs are missing, not zero)."""
    carbs = np.nan_to_num(np.asarray(carbs, dtype=float))
    if carbs.sum() <= 0:
        return [], []
    b = np.flatnonzero(np.nan_to_num(np.asarray(bolus, dtype=float)) >= bolus_min)
    c = np.flatnonzero(carbs > 0)

    def nearest(a, ref):
        if len(ref) == 0:
            return np.full(len(a), np.nan)
        pos = np.searchsorted(ref, a)
        lo, hi = ref[np.clip(pos - 1, 0, len(ref) - 1)], ref[np.clip(pos, 0, len(ref) - 1)]
        d = np.where(np.abs(lo - a) <= np.abs(hi - a), lo - a, hi - a).astype(float)
        d[np.abs(d) > window] = np.nan
        return d
    return list(-nearest(c, b)), list(~np.isnan(nearest(b, c)))


def logging_summary(series) -> dict:
    """How carbs are logged around boluses (R.185 of the forecasting repository): the share of carb entries at the
    bolus's own step, with no bolus within an hour, and entered 15 minutes or more after it; the share of boluses with
    carbs within an hour."""
    off = [e for s in series for e in logging_events(s[1], s[2])[0]]
    hit = [e for s in series for e in logging_events(s[1], s[2])[1]]
    if not off:
        return {"carb_entries": 0}
    o = np.array(off, float)
    return {"carb_entries": len(o), "at_bolus_step": round(float((o == 0).mean()), 4),
            "no_bolus_within_1h": round(float(np.isnan(o).mean()), 4),
            "entered_15min_or_more_after": round(float((o >= 3).mean()), 4),
            "boluses_with_carbs_within_1h": round(float(np.mean(hit)), 4) if hit else None}


def aimed(series) -> dict:
    """``series``: (glucose, bolus U per step, logged carbs g per step, basal U/h per step, mode) per person; mode is
    loop, pump, mdi or None. Corrections three ways: every person with no basal condition (``correction``), people a
    loop cannot touch, on a pump or injections, in windows of constant basal (``correction_fair``), and loop users
    (``correction_loop``)."""
    fair = [s for s in series if s[4] in ("pump", "mdi")]
    loop = [s for s in series if s[4] == "loop"]
    res = {"correction": summarise_events([correction_response(*s[:3]) for s in series], CORRECTION),
           "correction_fair": summarise_events([correction_response(*s[:4]) for s in fair], CORRECTION),
           "correction_loop": summarise_events([correction_response(*s[:3]) for s in loop], CORRECTION),
           # the fair corrections given into steady glucose (within 0.5 mg/dL a minute over the 30 minutes before)
           "correction_fair_steady": summarise_events([[e for e in correction_response(*s[:4]) if abs(e[3]) <= 0.5]
                                                       for s in fair], CORRECTION),
           "low": summarise_events([low_recovery(s[0]) for s in series], LOW)}
    if series and len(series[0]) > 5:
        # simulator only: the fair corrections with every carbohydrate eaten counted, logged or not
        res["correction_fair_eaten"] = summarise_events(
            [correction_response(s[0], s[1], s[5], s[3]) for s in fair], CORRECTION)
    res["meal"] = summarise_events([meal_response(s[0], s[1], s[2]) for s in series], MEAL)
    days = [e for s in series for e in low_carb_days(s[2])]
    res["low_carb_days"] = {"days": len(days), "share_under_130g": round(float(np.mean(days)), 4) if days else None}
    rise = [e for s in series for e in rises(s[0], s[2])]
    res["rises"] = {"events": len(rise), "share_with_logged_carbs": round(float(np.mean(rise)), 4) if rise else None}
    res["logging"] = {"all": logging_summary(series),
                      **{m: logging_summary([s for s in series if s[4] == m]) for m in ("loop", "pump", "mdi")}}
    blocks = [b for s in series for b in bound_blocks(s[0])]
    res["bound"] = {"blocks": len(blocks), "share_touching_40_or_400": round(float(np.mean(blocks)), 4) if blocks else None}
    return res


MODALITY = {"AID": "loop", "SAP": "pump", "MDI": "mdi"}


def _grid_series(frame, modality):
    import polars as pl
    series = []
    for (user,), part in frame.select("user_id", "ds", "glucose", "bolus", "carbs", "basal").sort(
            ["user_id", "ds"]).group_by("user_id", maintain_order=True):
        t = part["ds"].dt.epoch("s").to_numpy()
        idx = ((t - t[0]) // 300).astype(int)
        n = int(idx.max()) + 1
        grid = [np.full(n, np.nan), np.zeros(n), np.zeros(n), np.full(n, np.nan)]
        for a, col in zip(grid, ("glucose", "bolus", "carbs", "basal")):
            v = part[col].cast(pl.Float64).to_numpy()
            a[idx] = v if col in ("glucose", "basal") else np.nan_to_num(v)
        series.append((*grid, modality.get(user)))
    return series


def real_reference(train: Path, manifest: str, people: int, seed: int):
    """The realism gate's real people (``synthetic.ops``), their gate summaries and their series; and every ``fit``
    person on a pump or injections (MetaboNet's ``insulin_delivery_modality`` SAP or MDI), for the fair correction
    statistic, since the gate's sample holds few of them."""
    import polars as pl
    from synthetic import ops
    from synthetic.realism import person_metrics
    mod = (pl.scan_parquet(train).select(
        (pl.col("source_file").fill_null("unknown") + pl.lit(":") + pl.col("id").cast(pl.Utf8)).alias("u"),
        "insulin_delivery_modality").unique().collect())
    counts = mod.group_by("u").len()
    mixed = set(counts.filter(pl.col("len") > 1)["u"].to_list())
    modality = {u: MODALITY.get(m) for u, m in mod.iter_rows() if u not in mixed}
    ids = ops.people_with_role(manifest, "fit", people, seed)
    frame = ops.canonical_frame(train, ids)
    metrics = [m for m in (person_metrics(*a) for a in ops.person_arrays(frame)) if m]
    series = _grid_series(frame, modality)
    every = ops.people_with_role(manifest, "fit", 10**6, seed)
    open_ids = [u for u in every if modality.get(u) in ("pump", "mdi")]
    open_series = _grid_series(ops.canonical_frame(train, open_ids), modality)
    return metrics, series, open_series


@torch.no_grad()
def units(device="cuda", minutes=720) -> dict:
    """Single doses on every template body (the 30 of simglucose), in the full model on the GPU.

    Insulin: 1 U on top of the scheduled basal against an untouched twin, for the original insulin and each type by
    injection and by pump; the plasma insulin increase's onset (2 % of peak), half of peak and peak, and the minutes
    to half and 90 % of the dose absorbed, as medians over the bodies. Carbohydrate: 15 g through the rescue gut and
    through each body's own meal gut (no insulin change), minutes to half absorbed."""
    from synthetic.gpu import insulin as IN
    from synthetic.gpu import patient as U
    from synthetic.generators import uva_padova as up
    patients, _, _ = up._tables()
    _, T1DPatient, _ = up._simglucose()
    names = list(patients.index)
    base = np.stack([[float(patients.loc[n][k]) for k in U.PARAMS] for n in names])
    x0 = np.stack([np.array(T1DPatient(patients.loc[n].copy(), seed=1).state, float) for n in names])
    basal = np.array([float(patients.loc[n].u2ss * patients.loc[n].BW / 6000.0) for n in names])
    arms = [("original", base, np.zeros(len(names)))]
    for pump in (False, True):
        for kind in IN.TYPES:
            rows = [IN.apply_type(b, kind, pump) for b in base]
            arms.append((f"{kind}_{'pump' if pump else 'injection'}", np.stack([r[0] for r in rows]),
                         np.array([r[1] for r in rows])))
    B, A = len(names), len(arms)
    t = lambda a: torch.as_tensor(a, dtype=torch.float64, device=device)  # noqa: E731
    params = np.concatenate([a[1] for a in arms] * 2)
    pts = U.Patients(t(params), t(np.tile(x0, (2 * A, 1))), 16, tau=t(np.concatenate([a[2] for a in arms] * 2)))
    ip, ra = [], []
    vi = t(params[:, U.PARAMS.index("Vi")])
    for m in range(minutes):
        ins = t(np.tile(basal, 2 * A))
        if m == 0:
            ins[: A * B] += 1.0
        pts.step(torch.zeros(2 * A * B, dtype=torch.float64, device=device), ins)
        ip.append((pts.x[:, 5] / vi).cpu().numpy())
        ra.append((pts.p["ka1"] * pts.x[:, 10] + pts.p["ka2"] * pts.x[:, 11]).cpu().numpy())
    ip, ra = np.stack(ip, 1), np.stack(ra, 1)
    inc, ra_inc = ip[: A * B] - ip[A * B:], ra[: A * B] - ra[A * B:]
    res = {}
    for j, (name, _, _) in enumerate(arms):
        rows = []
        for b in range(B):
            c, r = np.r_[0.0, inc[j * B + b]], np.cumsum(ra_inc[j * B + b])
            i = int(c.argmax())
            rows.append((np.argmax(c >= 0.02 * c[i]), np.argmax(c >= c[i] / 2), i, np.argmax(r >= 0.5 * r[-1]) + 1,
                         np.argmax(r >= 0.9 * r[-1]) + 1))
        res[name] = dict(zip(("onset", "half_of_peak", "peak", "half_absorbed", "absorbed_90"),
                             np.median(np.array(rows, float), 0).round(1).tolist()))
    gut = U.Patients(t(base), t(np.zeros((B, 13))), 16, rescue_gut=True)
    meal = U.Patients(t(base), t(np.zeros((B, 13))), 16)
    r_res, r_meal = [], []
    for m in range(600):
        dose = t(np.full(B, 15.0 if m == 0 else 0.0))
        zero = torch.zeros(B, dtype=torch.float64, device=device)
        gut.step(zero, zero, dose)
        meal.step(dose, zero)
        r_res.append((U.RESCUE_GUT["kabs"] * gut.x[:, 15]).cpu().numpy())
        r_meal.append((meal.p["kabs"] * meal.x[:, 2]).cpu().numpy())
    half = lambda r: [float(np.argmax(c >= 0.5 * c[-1]) + 1) for c in np.cumsum(np.stack(r, 1), 1)]  # noqa: E731
    res["carbs_15g_half_absorbed"] = {"rescue_gut": float(np.median(half(r_res))),
                                      "meal_gut_median_of_templates": float(np.median(half(r_meal))),
                                      "meal_gut_p10_p90": np.percentile(half(r_meal), [10, 90]).round(1).tolist()}
    return res


def by_mode(metrics) -> dict:
    from synthetic.realism import KEY_METRICS
    res = {}
    for mode in BL.MODE_NAMES.values():
        sel = [m for m in metrics if m.get("_mode") == mode]
        res[mode] = {"people": len(sel), **{k: round(float(np.nanmedian([m.get(k, np.nan) for m in sel])), 2)
                                           for k in KEY_METRICS + ("tbr_54",)}} if sel else {}
    return res


def _tuning(generator=None):
    t = LC.tuning()
    for k, v in (generator or {}).items():
        setattr(t, k, v)
    return t


def _plan(job):
    index, seed, days, generator = job
    p = BT.plan(index, seed, _tuning(generator), days)
    p.rng_after_plan = None
    return p


def _life(job):
    p, life, days, seed, generator = job
    return BL.plan_life(p, _tuning(generator), life, days, seed)


def simulate(plans, life, days, seed, workers, generator=None, device="cuda"):
    from synthetic.realism import person_metrics
    with ProcessPoolExecutor(workers) as ex:
        extras = list(ex.map(_life, [(p, life, days, seed, generator) for p in plans], chunksize=16))
    plans, extras = BL.fit_settings(plans, extras, life, device=device)
    t0 = time.time()
    out = BL.LifeBatch(plans, extras, _tuning(generator), life, days, device, torch.float32, compile=True).run()
    gpu_s = time.time() - t0
    o = {k: v.double().cpu().numpy() if v.is_floating_point() else v.cpu().numpy() for k, v in out.items()}
    metrics, series = [], []
    for b in range(len(plans)):
        g, bol, logged = o["cgm"][b], o["bolus"][b], o["logged"][b]
        basal = (o["ins"][b] - bol) * 12.0
        mode = BL.MODE_NAMES[int(o["mode"][b])]
        m = person_metrics(g, basal, bol, logged)
        if m:
            m["_mode"] = mode
            metrics.append(m)
        series.append((g, bol, logged, basal, mode, o["carb"][b]))
    types = {}
    for x in extras:
        key = f"{BL.MODE_NAMES[x.mode]}:{x.insulin_type}"
        types[key] = types.get(key, 0) + 1
    bad = o["out_of_bounds"].astype(bool)
    return metrics, series, {"gpu_seconds": round(gpu_s), "insulin_types": types,
                             "out_of_bounds": int(bad.sum()),
                             "rescue_g_per_day": round(float(o["rescue"].sum() / len(plans) / days), 2),
                             "cf_true_median": round(float(np.median([x.cf_true for x in extras])), 1),
                             "cf_true_by_mode": {m: round(float(np.median([x.cf_true for x in extras
                                                                           if BL.MODE_NAMES[x.mode] == m])), 1)
                                                 for m in BL.MODE_NAMES.values()}}


# Targets of the recalibration: the gate's medians, the fair correction, recovery from a low, and the bound.
GATE_TARGETS = ("tir_70_180", "tbr_70", "tbr_54", "tar_250", "meal_rise")
AIMED_TARGETS = (("correction_fair", "drop_per_unit"), ("correction_fair", "half_drop_min"),
                 ("correction_fair", "rise_before"), ("meal", "peak_min"),
                 ("low", "glucose_30_min"), ("low", "glucose_60_min"))


def targets(rows, aim) -> dict:
    """The values scored against the real records, from gate rows (``key`` either side) and aimed statistics."""
    out = {m: r for r in rows for m in [r["metric"]] if m in GATE_TARGETS}
    return out, {f"{a}.{b}": aim[a][b]["median_of_people"] for a, b in AIMED_TARGETS} | {
        "bound": aim["bound"]["share_touching_40_or_400"],
        "rises": (aim.get("rises") or {}).get("share_with_logged_carbs")}


def distance(sim_rows, sim_aim, real_aim) -> tuple[float, dict]:
    """Mean absolute log ratio of each target, simulated against real (0.1 is about 10 % off on average)."""
    errs = {}
    for r in sim_rows:
        if r["metric"] in GATE_TARGETS:
            errs[r["metric"]] = abs(np.log((r["synthetic_median"] + 0.1) / (r["real_median"] + 0.1)))
    _, s = targets([], sim_aim)
    _, t = targets([], real_aim)
    for k in s:
        if s[k] is not None and t[k] is not None:
            eps = 0.01 if k == "bound" else 0.1
            errs[k] = abs(np.log((s[k] + eps) / (t[k] + eps)))
    return round(float(np.mean(list(errs.values()))), 4), {k: round(float(v), 3) for k, v in errs.items()}


def arms_of(spec: str) -> dict:
    """Arms to run: the four additions variants on today's defaults (``variants``); a grid of
    ``synthetic.gpu.calibrate`` (``grid:NAME``), each entry on top of grid 6 with both additions on; or
    ``final:NAME:ENTRY``: the original model with grid 6, and the original, each addition and both with the entry on top
    of grid 6. Every arm names both additions, so it does not depend on today's defaults."""
    if spec == "variants":
        return {k: (v, None) for k, v in VARIANTS.items()}
    if spec.startswith("behaviour:"):
        # behaviour:GRIDNAME -- a grid of synthetic.gpu.calibrate on today's defaults (rescue gut on, nothing else)
        from synthetic.gpu import calibrate as CAL
        grid = getattr(CAL, spec.split(":")[1])
        return {k: ({**OFF, "rescue_gut": True, **{a: b for a, b in v.items() if a != "generator"}}, v.get("generator"))
                for k, v in grid.items()}
    if spec == "logging":
        # carbs logged through the bolus calculator (section 9), on today's defaults (grid 7, rescue gut on)
        base = {**OFF, "rescue_gut": True}
        return {"grid7": (base, None), "wizard": ({**base, "wizard_logging": True}, None),
                "wizard_no_late": ({**base, "wizard_logging": True,
                                    "late_log_share": {BL.LOOP: 0.0, BL.PUMP: 0.0, BL.MDI: 0.0}}, None)}
    if spec == "logging_tune":
        # section 9, round 2: more meals through the calculator, fewer logged alone (shares loop, pump, injections)
        base = {**OFF, "rescue_gut": True, "wizard_logging": True}
        m = lambda a, b, c: {BL.LOOP: a, BL.PUMP: b, BL.MDI: c}  # noqa: E731
        return {"wizard": (base, None),
                "tune_a": ({**base, "wizard_share": m(0.8, 1.0, 0.6), "alone_log_share": m(0.5, 0.2, 0.7)}, None),
                "tune_b": ({**base, "wizard_share": m(0.8, 1.0, 0.6), "alone_log_share": m(0.3, 0.1, 0.5)}, None),
                "tune_c": ({**base, "wizard_share": m(0.9, 1.0, 0.7), "alone_log_share": m(0.3, 0.1, 0.5)}, None)}
    if spec == "meals":
        # meal composition, piece by piece, on today's defaults (grid 7, rescue gut on)
        base = {**OFF, "rescue_gut": True}
        comp = {"meal_composition": True}
        div = {"diet_types": True, "meal_speed_log_sd": 0.2, "breakfast_speed": 1.2}
        return {"grid7": (base, None), "composition": ({**base, **comp}, None),
                "composition_fat_resistance": ({**base, **comp, "meal_fat_resistance": True}, None),
                "composition_protein": ({**base, **comp, "meal_protein_glucose": True}, None),
                "composition_diets_speed": ({**base, **comp, **div}, None),
                "all": ({**base, **comp, **div, "meal_fat_resistance": True, "meal_protein_glucose": True}, None)}
    if spec == "meals_carbref":
        base = {**OFF, "rescue_gut": True}
        comp = {"meal_composition": True, "meal_reference": "carbs"}
        div = {"diet_types": True, "meal_speed_log_sd": 0.2, "breakfast_speed": 1.2}
        return {"composition_carbref": ({**base, **comp}, None),
                "all_carbref": ({**base, **comp, **div, "meal_fat_resistance": True, "meal_protein_glucose": True}, None)}
    if spec.startswith("action:"):
        # action:S1,S2:R1,R2[:SD[:MEAL]] -- insulin action scaled on today's defaults, no other addition
        _, ss, rs, *rest = spec.split(":")
        sd = float(rest[0]) if rest else 0.0
        meal = float(rest[1]) if len(rest) > 1 else 1.0
        return {f"action_s{s_}_r{r_}_sd{sd}_meal{meal}": (
            {**OFF, "insulin_action": True, "action_sensitivity": (float(s_), sd), "action_speed": (float(r_), 0.0),
             "action_meal_doses": meal}, None) for s_ in ss.split(",") for r_ in rs.split(",")}
    if spec.startswith("action_final:"):
        # action_final:S:SD:R[:MEAL] -- today's defaults; the action scaling alone, with insulin types, with the rescue gut,
        # and with both
        _, s_, sd, r_, *meal = spec.split(":")
        act = {"insulin_action": True, "action_sensitivity": (float(s_), float(sd)), "action_speed": (float(r_), 0.0),
               "action_meal_doses": float(meal[0]) if meal else 1.0}
        return {"grid7": (OFF, None), "action": ({**OFF, **act}, None),
                "action_insulin_types": ({**OFF, **act, "insulin_types": True}, None),
                "action_rescue_gut": ({**OFF, **act, "rescue_gut": True}, None),
                "action_both": ({**act, "insulin_types": True, "rescue_gut": True}, None)}
    from synthetic.gpu import calibrate as CAL
    kind, name, *entry = spec.split(":")
    grid = getattr(CAL, name)
    g6_life = {a: b for a, b in CAL.GRID6_SETTING.items() if a != "generator"}
    g6_gen = CAL.GRID6_SETTING["generator"]
    on = {"insulin_types": True, "rescue_gut": True}

    def arm(v, additions):
        return ({**g6_life, **{a: b for a, b in v.items() if a != "generator"}, **additions},
                {**g6_gen, **(v.get("generator") or {})})
    if kind == "grid":
        return {k: arm(v, on) for k, v in grid.items()}
    v = grid[entry[0]]
    return {"original_old_calibration": arm({}, OFF), "original_new_calibration": arm(v, OFF),
            "insulin_types_new_calibration": arm(v, {**OFF, "insulin_types": True}),
            "rescue_gut_new_calibration": arm(v, {**OFF, "rescue_gut": True}),
            "additions_new_calibration": arm(v, on)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--people", type=int, default=1000)
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--arms", default="variants", help="variants, grid:GRIDNAME or final:GRIDNAME:ENTRY")
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--real-people", type=int, default=150)
    ap.add_argument("--real-seed", type=int, default=42, help="The realism command's default seed.")
    ap.add_argument("--units", action="store_true", help="Also the single-dose checks on the template bodies.")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    from synthetic.realism import compare
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "additions.json"
    report = json.loads(path.read_text()) if path.exists() else {}
    if args.units and "units" not in report:
        report["units"] = units()
        path.write_text(json.dumps(report, indent=1, default=float))
    t0 = time.time()
    real_m, real_s, real_open = real_reference(args.train, args.manifest, args.real_people, args.real_seed)
    real_aim = aimed(real_s)
    open_aim = aimed(real_open)
    real_aim["correction_fair"] = open_aim["correction_fair"]   # every fit person on a pump or injections
    real_aim["correction_fair"]["people"] = len(real_open)
    real_aim["correction_fair_steady"] = open_aim["correction_fair_steady"]
    report["real"] = {"people": len(real_m), "aimed": real_aim, "seconds": round(time.time() - t0)}
    print("real", json.dumps(report["real"]), flush=True)
    base = BL.Life.load()
    plans_by = {}
    for name, (change, generator) in arms_of(args.arms).items():
        if name in report:
            continue
        t1 = time.time()
        key = json.dumps(generator, sort_keys=True)
        if key not in plans_by:
            with ProcessPoolExecutor(args.workers) as ex:
                plans_by[key] = list(ex.map(_plan, [(i, args.seed, args.days, generator) for i in range(args.people)],
                                            chunksize=16))
        life = replace(base, **change)
        metrics, series, info = simulate(plans_by[key], life, args.days, args.seed, args.workers, generator)
        rows, passed = compare(real_m, [{k: v for k, v in m.items() if k != "_mode"} for m in metrics])
        aim = aimed(series)
        dist, parts = distance(rows, aim, real_aim)
        report[name] = {"change": {k: str(v) for k, v in change.items()}, "generator": generator,
                        "people": args.people, "days": args.days, "seed": args.seed, "gate_passed": passed,
                        "gate": rows, "by_mode": by_mode(metrics), "aimed": aim, "distance": dist,
                        "distance_parts": parts, **info, "seconds": round(time.time() - t1)}
        path.write_text(json.dumps(report, indent=1, default=float))
        print(name, json.dumps({"distance": dist, "parts": parts, "passed": passed, **info}), flush=True)


if __name__ == "__main__":
    main()
