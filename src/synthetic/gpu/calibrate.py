#!/usr/bin/env python3
"""Calibrate the imperfect behaviour (``synthetic.gpu.life``) against Livia's own records, on the GPU.

Anton Kulaga (2026-12-02): the open-loop pump and injection groups were far too smooth; look at
Livia's pre-pump (injections) and pump (open-loop) records for how often a person is below 70 and above 250. This
script runs the same people under a grid of behaviour settings and scores each delivery group against her numbers
(``check.LIVIA``): time below 70 and 54, time above 250, lows and highs a week, rebounds within four hours, and
the days with a low or a high. Closed-loop users are reported beside them with no target of Livia's, since she has
not used a loop. The score of a group is the mean absolute log ratio of the simulated median to her value over those
metrics, so 0.1 is about 10 % off on average.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from synthetic.gpu import life as BL
from synthetic.gpu import generator_behaviour as BT
from synthetic.gpu import check as LC
from synthetic.gpu import stats as RS

SCORED = ("tbr70", "tbr54", "tar250", "low_episodes_per_week", "high250_episodes_per_week", "low_then_250_per_week",
          "high_then_low_per_week", "days_with_low", "days_above_250", "mean")
AGGRESSIVE = {"dose_bias": (1.1, 1.8)}
PREBOLUS = {"mdi_timing": (-30, 15), "late_bolus_share": (0.0, 0.2)}
GRID2 = {
    "aggressive": AGGRESSIVE,
    "aggressive_notice_slow": {**AGGRESSIVE, "low_notice": (0.15, 0.5)},
    "aggressive_notice_mid": {**AGGRESSIVE, "low_notice": (0.3, 0.8)},
    "more_aggressive": {"dose_bias": (1.2, 2.0)},
    "more_aggressive_notice_slow": {"dose_bias": (1.2, 2.0), "low_notice": (0.15, 0.5)},
}
# Round 3, on the simulator with the automatic-bolus floor and realistic illness (3 December): grid 2's best had run
# high because of the illness bug, so with it fixed the population goes low too often and high too rarely.
GRID3 = {
    "bias_1.2_2.0": {},
    "bias_1.1_1.8": {"dose_bias": (1.1, 1.8)},
    "bias_1.0_1.6": {"dose_bias": (1.0, 1.6)},
    "bias_1.1_1.8_correct_0.6": {"dose_bias": (1.1, 1.8), "p_correct_above_250": 0.6},
    "bias_1.0_1.6_correct_0.6": {"dose_bias": (1.0, 1.6), "p_correct_above_250": 0.6},
    "bias_1.1_1.8_late_0.5": {"dose_bias": (1.1, 1.8), "late_bolus_share": (0.0, 0.5)},
    "bias_1.0_1.6_correct_0.6_late_0.5": {"dose_bias": (1.0, 1.6), "p_correct_above_250": 0.6,
                                          "late_bolus_share": (0.0, 0.5)},
}
# MetaboNet's training people with a week or more of sensor data, medians by delivery mode, computed 2026-12-02.
METABONET = {"loop": {"mean": 151, "tbr70": 0.023, "tbr54": 0.0036, "tar250": 0.055, "low_episodes_per_week": 6.4,
                      "high250_episodes_per_week": 7.5, "low_then_250_per_week": 0.9},
             "pump": {"mean": 161, "tbr70": 0.033, "tbr54": 0.0068, "tar250": 0.083, "low_episodes_per_week": 6.8,
                      "high250_episodes_per_week": 8.4, "low_then_250_per_week": 1.0},
             "mdi": {"mean": 164, "tbr70": 0.038, "tbr54": 0.0062, "tar250": 0.095, "low_episodes_per_week": 5.5,
                     "high250_episodes_per_week": 5.6, "low_then_250_per_week": 0.5}}
GRID = {
    "base": {},
    "aggressive": AGGRESSIVE,
    "prebolus": PREBOLUS,
    "aggressive_prebolus": {**AGGRESSIVE, **PREBOLUS},
    "aggressive_prebolus_target_80_120": {**AGGRESSIVE, **PREBOLUS, "correction_target": (80.0, 120.0)},
    "aggressive_prebolus_stacking": {**AGGRESSIVE, **PREBOLUS,
                                     "stack": {BL.LOOP: (0.0, 0.3), BL.PUMP: (0.2, 0.7), BL.MDI: (0.4, 0.9)}},
    "all": {**AGGRESSIVE, **PREBOLUS, "correction_target": (80.0, 120.0),
            "stack": {BL.LOOP: (0.0, 0.3), BL.PUMP: (0.2, 0.7), BL.MDI: (0.4, 0.9)}},
    "all_small_rescue": {**AGGRESSIVE, **PREBOLUS, "correction_target": (80.0, 120.0),
                         "stack": {BL.LOOP: (0.0, 0.3), BL.PUMP: (0.2, 0.7), BL.MDI: (0.4, 0.9)},
                         "rescue_g_per_kg": (0.12, 0.3)},
}


def _base(job):
    index, seed, days = job
    p = BT.plan(index, seed, LC.tuning(), days)
    p.rng_after_plan = None
    return p


def _life(job):
    p, life, days, seed = job
    return BL.plan_life(p, LC.tuning(), life, days, seed)


def score(per, mode, targets=None):
    sel = [q for q in per if q["_mode"] == mode]
    med = {m: float(np.nanmedian([q.get(m, np.nan) for q in sel])) for m in SCORED}
    target = (targets or LC.LIVIA).get(mode)
    if not target:
        return med, None
    errs = [abs(np.log((med[m] + 1e-3) / (target[m] + 1e-3))) for m in SCORED if m in target]
    return med, round(float(np.mean(errs)), 3)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--people", type=int, default=512)
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--settings", nargs="+", default=None)
    ap.add_argument("--grid", default="GRID", help="GRID (first round), GRID2 (low reaction delay) or GRID3 (after the fixes).")
    ap.add_argument("--target", default="livia", choices=("livia", "metabonet"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "life_calibration.json"
    path = args.out / f"life_calibration_{args.grid.lower()}.json"
    report = json.loads(path.read_text()) if path.exists() else {"livia": LC.LIVIA}
    with ProcessPoolExecutor(args.workers) as ex:
        plans = list(ex.map(_base, [(i, args.seed, args.days) for i in range(args.people)], chunksize=16))
    for name in args.settings or list(globals()[args.grid]):
        if name in report:
            continue
        t0 = time.time()
        grid = globals()[args.grid]
        life = replace(BL.Life.load(), **grid[name])
        with ProcessPoolExecutor(args.workers) as ex:
            extras = list(ex.map(_life, [(p, life, args.days, args.seed) for p in plans], chunksize=16))
        plans_s, extras = BL.fit_settings(plans, extras, life)
        out = BL.LifeBatch(plans_s, extras, LC.tuning(), life, args.days, "cuda", torch.float32, compile=True).run()
        o = {k: v.double().cpu().numpy() if v.is_floating_point() else v.cpu().numpy() for k, v in out.items()}
        per = []
        for b, p in enumerate(plans):
            ins = o["ins"][b]
            bolus = np.clip(ins - np.median(ins), 0, None)
            st = RS.person_stats(o["cgm"][b], bolus, ins - bolus, o["carb"][b], None, float(p.params[0]))
            if st:
                st.update(LC.episodes(o["cgm"][b]))
                st["_mode"] = BL.MODE_NAMES[int(o["mode"][b])]
                per.append(st)
        bad = o["out_of_bounds"].astype(bool)
        entry = {"change": {k: str(v) for k, v in grid[name].items()}, "seconds": round(time.time() - t0)}
        for mode in BL.MODE_NAMES.values():
            med, sc = score(per, mode, METABONET if args.target == "metabonet" else LC.LIVIA)
            k = [i for i, m in BL.MODE_NAMES.items() if m == mode][0]
            entry[mode] = {f"score_vs_{args.target}": sc, "out_of_bounds": [int(bad[o["mode"] == k].sum()), int((o["mode"] == k).sum())],
                           **{m: round(v, 4) for m, v in med.items()}}
        report[name] = entry
        path.write_text(json.dumps(report, indent=1))
        print(name, json.dumps({m: (entry[m][f"score_vs_{args.target}"], entry[m]["tbr70"], entry[m]["tar250"], entry[m]["mean"],
                                    entry[m]["low_episodes_per_week"], entry[m]["out_of_bounds"])
                                for m in BL.MODE_NAMES.values()}), flush=True)


if __name__ == "__main__":
    main()
