#!/usr/bin/env python3
"""Run imperfect people (``synthetic.gpu.life``) on the GPU and report realism by delivery mode and the bound.

The generator's settings (loop and body drifts) and the behaviour's come from ``simulation.yaml``; with a loop share
of 0.35 and the life module's injecting share of the rest, the mix is about 35 % closed loop, 25 % open-loop pump and
40 % injections. Reports, by delivery mode and age group, the statistics of
synthetic.gpu.stats (10th, 50th and 90th percentile over people), and how many people left 40 to 400 mg/dL.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from synthetic.gpu import life as BL
from synthetic.gpu import generator_behaviour as BT
from synthetic.gpu import stats as RS
from synthetic.generators import uva_padova as up

# The generator's own settings (its loop and body drifts), from simulation.yaml.
SETTING = BL.load_config()["generator"]
METRICS = ("mean", "tir", "tbr70", "tbr54", "tar180", "tar250", "cv_whole", "day_to_day_cv", "tdd_per_kg", "rescues",
           "low_episodes_per_week", "high250_episodes_per_week", "low_then_250_per_week", "high_then_low_per_week",
           "days_with_low", "days_above_250", "at_floor_40", "at_ceiling_400")
# Livia's own records (the public GlucoseDao datasets, computed 2026-12-02 the same way as episodes() below):
# injections before her pump, and her open-loop pump months.
LIVIA = {"mdi": {"mean": 137, "tbr70": 0.083, "tbr54": 0.017, "tar250": 0.033, "low_episodes_per_week": 12.7,
                 "high250_episodes_per_week": 4.25, "low_then_250_per_week": 1.29, "high_then_low_per_week": 0.7,
                 "days_with_low": 0.84, "days_above_250": 0.44},  # her pre-pump file is interpolated; no floor counts
         "pump": {"mean": 157, "tbr70": 0.047, "tbr54": 0.010, "tar250": 0.062, "low_episodes_per_week": 7.3,
                  "high250_episodes_per_week": 7.3, "low_then_250_per_week": 1.43, "high_then_low_per_week": 0.68,
                  "days_with_low": 0.67, "days_above_250": 0.74,
                  "at_floor_40": 0.0007, "at_ceiling_400": 0.0012}}


def _runs(mask, minlen=3):
    m = np.diff(np.r_[0, mask.astype(int), 0])
    return [(a, b) for a, b in zip(np.flatnonzero(m == 1), np.flatnonzero(m == -1)) if b - a >= minlen]


def episodes(g):
    """Lows (15 min or more below 70), highs (15 min or more above 250), and rebounds within four hours, per week."""
    days = len(g) / 288
    lows, highs = _runs(g < 70), _runs(g > 250)
    d = g[: int(days) * 288].reshape(-1, 288)
    return {"low_episodes_per_week": len(lows) / days * 7, "high250_episodes_per_week": len(highs) / days * 7,
            "low_then_250_per_week": sum((g[b: b + 48] > 250).any() for _, b in lows) / days * 7,
            "high_then_low_per_week": sum((g[b: b + 48] < 70).any() for _, b in highs) / days * 7,
            "days_with_low": float((d < 70).any(1).mean()), "days_above_250": float((d > 250).any(1).mean()),
            "at_floor_40": float((g <= 40).mean()), "at_ceiling_400": float((g >= 400).mean())}


def tuning():
    t = up.Tuning.from_json(None)
    for k, v in SETTING.items():
        setattr(t, k, v)
    return t


def _plan(job):
    index, seed, days = job
    p = BT.plan(index, seed, tuning(), days)
    p.rng_after_plan = None
    return p, BL.plan_life(p, tuning(), BL.Life.load(), days, seed)


def summarise(per):
    res = {}
    groups = [("all", per)] + [(f"mode={m}", [q for q in per if q["_mode"] == m]) for m in BL.MODE_NAMES.values()] \
        + [(f"group={g}", [q for q in per if q["_group"] == g]) for g in ("adult", "adolescent", "child")]
    for key, sel in groups:
        if sel:
            res[key] = {"people": len(sel), **{m: [round(float(np.nanpercentile([q.get(m, np.nan) for q in sel], pc)), 4)
                                                   for pc in (10, 50, 90)] for m in METRICS}}
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--people", type=int, default=2000)
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dump", action="store_true", help="Also save every person's series to people.npz.")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        pairs = list(ex.map(_plan, [(i, args.seed, args.days) for i in range(args.people)], chunksize=16))
    plans, extras = [p for p, _ in pairs], [x for _, x in pairs]
    plans, extras = BL.fit_settings(plans, extras, BL.Life.load())
    t1 = time.time()
    out = BL.LifeBatch(plans, extras, tuning(), BL.Life.load(), args.days, "cuda", torch.float32, compile=True).run()
    t2 = time.time()
    o = {k: v.double().cpu().numpy() if v.is_floating_point() else v.cpu().numpy() for k, v in out.items()}
    per = []
    for b, p in enumerate(plans):
        ins = o["ins"][b]
        base = np.median(ins)
        bolus = np.clip(ins - base, 0, None)
        st = RS.person_stats(o["cgm"][b], bolus, ins - bolus, o["carb"][b], None, float(p.params[0]))
        if st:
            st.update(episodes(o["cgm"][b]))
            st["_mode"] = BL.MODE_NAMES[int(o["mode"][b])]
            st["_group"] = p.person.base_name.split("#")[0]
            per.append(st)
    bad = o["out_of_bounds"].astype(bool)
    report = {"setting": SETTING, "livia": LIVIA, "people": len(plans), "days": args.days, "plan_seconds": round(t1 - t0),
              "gpu_seconds": round(t2 - t1),
              "out_of_bounds": {m: [int(bad[o["mode"] == k].sum()), int((o["mode"] == k).sum())]
                                for k, m in BL.MODE_NAMES.items()},
              "gsub_min_percentiles": [round(float(np.percentile(o["gsub_min"], q)), 1) for q in (1, 10, 50)],
              "gsub_max_percentiles": [round(float(np.percentile(o["gsub_max"], q)), 1) for q in (50, 90, 99)],
              **summarise(per)}
    if args.dump:
        np.savez_compressed(args.out / "people.npz", **{k: o[k] for k in ("cgm", "gsub", "ins", "carb", "mode", "gsub_min", "gsub_max")},
                            group=np.array([p.person.base_name for p in plans]), bw=np.array([float(p.params[0]) for p in plans]),
                            sched=np.stack([p.sched for p in plans]), la=np.stack([x.la[::5] * 5 for x in extras]),
                            asleep=np.stack([x.asleep for x in extras]), site=np.stack([x.site_eff[::5] for x in extras]),
                            stack=np.array([x.stack for x in extras]), cf=np.array([x.cf for x in extras]),
                            cf_true=np.array([x.cf_true for x in extras]), cr_true=np.array([x.cr_true for x in extras]),
                            cf_template=np.array([float(p.quest.CF) for p in plans]), cr_template=np.array([float(p.quest.CR) for p in plans]), loop_on=np.stack([x.loop_on for x in extras]))
    (args.out / "life_check.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("out_of_bounds", "gsub_min_percentiles", "gsub_max_percentiles",
                                             "gpu_seconds")}), flush=True)
    for key in ("mode=loop", "mode=pump", "mode=mdi", "group=child"):
        if key in report:
            print(key, json.dumps({m: report[key][m][1] for m in METRICS if m in report[key]}), flush=True)


if __name__ == "__main__":
    main()
