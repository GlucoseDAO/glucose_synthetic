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

VARIANTS = {
    "original": {},
    "insulin_types": {"insulin_types": True},
    "rescue_gut": {"rescue_gut": True},
    "both": {"insulin_types": True, "rescue_gut": True},
}


def _window_ok(w, share=0.8):
    return np.isfinite(w).mean() >= share


def correction_response(g, bolus, carbs):
    """[minutes to half the drop, minutes to the nadir, drop per unit] for each isolated correction bolus."""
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
        w = g[i: i + 37]
        if not _window_ok(w):
            continue
        k = int(np.nanargmin(w))
        drop = g[i] - w[k]
        if drop < 20:
            continue
        half = int(np.argmax(np.nan_to_num(w, nan=np.inf) <= g[i] - drop / 2))
        out.append((half * 5.0, k * 5.0, drop / bolus[i]))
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


AIMED = {"correction": (correction_response, ("half_drop_min", "nadir_min", "drop_per_unit")),
         "low": (low_recovery, ("back_to_70_min", "back_to_80_min", "glucose_30_min", "glucose_60_min",
                                "highest_2h"))}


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
                     "median_of_people": round(float(np.nanmedian(people[:, j])), 1) if len(people) else None}
    return res


def aimed(series) -> dict:
    """``series``: (glucose, bolus U per step, logged carbs g per step) per person."""
    return {key: summarise_events([fn(*(s if key == "correction" else s[:1])) for s in series], names)
            for key, (fn, names) in AIMED.items()}


def real_reference(train: Path, manifest: str, people: int, seed: int):
    """The realism gate's real people (``synthetic.ops``), their gate summaries and their aimed statistics."""
    import polars as pl
    from synthetic import ops
    from synthetic.realism import person_metrics
    ids = ops.people_with_role(manifest, "fit", people, seed)
    frame = ops.canonical_frame(train, ids)
    metrics = [m for m in (person_metrics(*a) for a in ops.person_arrays(frame)) if m]
    series = []
    for _key, part in frame.select("user_id", "ds", "glucose", "bolus", "carbs").sort(["user_id", "ds"]).group_by(
            "user_id", maintain_order=True):
        t = part["ds"].dt.epoch("s").to_numpy()
        idx = ((t - t[0]) // 300).astype(int)
        n = int(idx.max()) + 1
        grid = [np.full(n, np.nan), np.zeros(n), np.zeros(n)]
        for a, col in zip(grid, ("glucose", "bolus", "carbs")):
            v = part[col].cast(pl.Float64).to_numpy()
            a[idx] = v if col == "glucose" else np.nan_to_num(v)
        series.append(tuple(grid))
    return metrics, series


def _plan(job):
    index, seed, days = job
    p = BT.plan(index, seed, LC.tuning(), days)
    p.rng_after_plan = None
    return p


def _life(job):
    p, life, days, seed = job
    return BL.plan_life(p, LC.tuning(), life, days, seed)


def simulate(plans, life, days, seed, workers, device="cuda"):
    from synthetic.realism import person_metrics
    with ProcessPoolExecutor(workers) as ex:
        extras = list(ex.map(_life, [(p, life, days, seed) for p in plans], chunksize=16))
    plans, extras = BL.fit_settings(plans, extras, life, device=device)
    t0 = time.time()
    out = BL.LifeBatch(plans, extras, LC.tuning(), life, days, device, torch.float32, compile=True).run()
    gpu_s = time.time() - t0
    o = {k: v.double().cpu().numpy() if v.is_floating_point() else v.cpu().numpy() for k, v in out.items()}
    metrics, series = [], []
    for b in range(len(plans)):
        g, bol, logged = o["cgm"][b], o["bolus"][b], o["logged"][b]
        m = person_metrics(g, (o["ins"][b] - bol) * 12.0, bol, logged)
        if m:
            m["_mode"] = BL.MODE_NAMES[int(o["mode"][b])]
            metrics.append(m)
        series.append((g, bol, logged))
    types = {}
    for x in extras:
        key = f"{BL.MODE_NAMES[x.mode]}:{x.insulin_type}"
        types[key] = types.get(key, 0) + 1
    bad = o["out_of_bounds"].astype(bool)
    return metrics, series, {"gpu_seconds": round(gpu_s), "insulin_types": types,
                             "out_of_bounds": int(bad.sum()),
                             "rescue_g_per_day": round(float(o["rescue"].sum() / len(plans) / days), 2)}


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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--people", type=int, default=1000)
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--real-people", type=int, default=150)
    ap.add_argument("--real-seed", type=int, default=42, help="The realism command's default seed.")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    from synthetic.realism import compare
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "additions.json"
    report = json.loads(path.read_text()) if path.exists() else {}
    if "units" not in report:
        report["units"] = units()
        print("units", json.dumps(report["units"]), flush=True)
        path.write_text(json.dumps(report, indent=1, default=float))
    t0 = time.time()
    real_m, real_s = real_reference(args.train, args.manifest, args.real_people, args.real_seed)
    report["real"] = {"people": len(real_m), "aimed": aimed(real_s), "seconds": round(time.time() - t0)}
    print("real", json.dumps(report["real"]), flush=True)
    with ProcessPoolExecutor(args.workers) as ex:
        plans = list(ex.map(_plan, [(i, args.seed, args.days) for i in range(args.people)], chunksize=16))
    base = BL.Life.load()
    for name in args.variants:
        t1 = time.time()
        life = replace(base, **VARIANTS[name])
        metrics, series, info = simulate(plans, life, args.days, args.seed, args.workers)
        rows, passed = compare(real_m, [{k: v for k, v in m.items() if k != "_mode"} for m in metrics])
        report[name] = {"change": VARIANTS[name], "people": args.people, "days": args.days, "seed": args.seed,
                        "gate_passed": passed, "gate": rows, "by_mode": by_mode(metrics), "aimed": aimed(series),
                        **info, "seconds": round(time.time() - t1)}
        path.write_text(json.dumps(report, indent=1, default=float))
        print(name, json.dumps({"passed": passed, "aimed": report[name]["aimed"], **info}), flush=True)


if __name__ == "__main__":
    main()
