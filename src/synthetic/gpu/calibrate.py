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

TAILS = ("at_floor_40", "at_ceiling_400")
SCORED = ("tbr70", "tbr54", "tar250", "low_episodes_per_week", "high250_episodes_per_week", "low_then_250_per_week",
          "high_then_low_per_week", "days_with_low", "days_above_250", "mean", "at_floor_40", "at_ceiling_400")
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
# Round 4: grid 3's gentler dosing fixed the lows, but no behaviour setting moved the highs (above 250 at about
# half MetaboNet's). Highs in real records come from boluses missed or too small for the meal and from highs found
# late, so this grid varies the generator's missed boluses and carb-counting error and how often people look.
GENTLE = {"dose_bias": (1.0, 1.6)}
FEW_CHECKS = {"checks_per_day": {BL.LOOP: (5, 14), BL.PUMP: (4, 10), BL.MDI: (2, 6)}}
GRID4 = {
    "gentle": GENTLE,
    "gentle_miss_0.1_0.4": {**GENTLE, "generator": {"miss_bolus_prob": [0.10, 0.40]}},
    "gentle_count_0.2_0.6": {**GENTLE, "generator": {"carb_count_sigma": [0.20, 0.60]}},
    "gentle_few_checks": {**GENTLE, **FEW_CHECKS},
    "gentle_miss_count": {**GENTLE, "generator": {"miss_bolus_prob": [0.10, 0.40], "carb_count_sigma": [0.20, 0.60]}},
    "gentle_miss_count_few_checks": {**GENTLE, **FEW_CHECKS,
                                     "generator": {"miss_bolus_prob": [0.10, 0.40], "carb_count_sigma": [0.20, 0.60]}},
    "bias_0.9_1.5_miss_count_few_checks": {"dose_bias": (0.9, 1.5), **FEW_CHECKS,
                                           "generator": {"miss_bolus_prob": [0.10, 0.40], "carb_count_sigma": [0.20, 0.60]}},
}
# Round 5: missed boluses and carb-counting error raised the highs only a little, and loop users least (above 250 at
# 2.6 % against 5.5 %). The generator scales every meal to 0.6 to 1.0 of its plan with a 25 % day-to-day spread, and
# the loop may give three times basal (two here), so this grid tries larger and more varied meals, a loop that may
# give at most 1.5 times basal, and more failed infusion sites, on top of grid 4's misses and miscounts.
MC = {"miss_bolus_prob": [0.10, 0.40], "carb_count_sigma": [0.20, 0.60]}
MEALS = {"meal_scale": [0.8, 1.3]}
MEALVAR = {"meal_size_sigma": 0.4}
GRID5 = {
    "miss_count": {**GENTLE, "generator": MC},
    "miss_count_meals": {**GENTLE, "generator": {**MC, **MEALS}},
    "miss_count_meals_var": {**GENTLE, "generator": {**MC, **MEALS, **MEALVAR}},
    "miss_count_cap_1.5": {**GENTLE, "generator": {**MC, "loop_max_basal_multiple": 1.5}},
    "miss_count_meals_var_cap_1.5": {**GENTLE, "generator": {**MC, **MEALS, **MEALVAR, "loop_max_basal_multiple": 1.5}},
    "miss_count_meals_var_cap_1.5_sites": {**GENTLE, "site_fail_per_day": (0.03, 0.12),
                                           "generator": {**MC, **MEALS, **MEALVAR, "loop_max_basal_multiple": 1.5}},
}
# Round 6: grid 5's larger, more varied meals matched MetaboNet's medians in every mode but left the tails fat (time
# above 400 at 0.35 to 0.6 %, three to five times Livia's sensor ceiling rate). This grid scores the time at 40 and
# 400 beside the medians and steps the meals and the miscounts between grids 4 and 5.
CAP = {"loop_max_basal_multiple": 1.5}
GRID6 = {
    "meals_1.2_var_0.3": {**GENTLE, "generator": {**MC, **CAP, "meal_scale": [0.8, 1.2], "meal_size_sigma": 0.3}},
    "meals_1.2_var_0.3_count_0.5": {**GENTLE, "generator": {**CAP, "miss_bolus_prob": [0.10, 0.40],
                                                            "carb_count_sigma": [0.15, 0.50], "meal_scale": [0.8, 1.2],
                                                            "meal_size_sigma": 0.3}},
    "meals_1.1_var_0.3": {**GENTLE, "generator": {**MC, **CAP, "meal_scale": [0.75, 1.1], "meal_size_sigma": 0.3}},
    "meals_1.3_var_0.25": {**GENTLE, "generator": {**MC, **CAP, "meal_scale": [0.8, 1.3], "meal_size_sigma": 0.25}},
    "meals_1.2_var_0.3_bias_1.1_1.7": {"dose_bias": (1.1, 1.7),
                                       "generator": {**MC, **CAP, "meal_scale": [0.8, 1.2], "meal_size_sigma": 0.3}},
    "meals_1.2_var_0.3_miss_0.3": {**GENTLE, "generator": {**CAP, "miss_bolus_prob": [0.05, 0.30],
                                                           "carb_count_sigma": [0.20, 0.60], "meal_scale": [0.8, 1.2],
                                                           "meal_size_sigma": 0.3}},
}
# Round 7 (5 December), run by synthetic.gpu.additions with insulin types and the rescue gut on, and scored there
# against MetaboNet's fit people on time in range, below 70 and 54, above 250, the rise after a meal, the fair
# correction (pump and injections, constant basal), recovery from a low and the share touching 40 or 400. The slower
# standard insulin raised the rise after a meal and the highs, and the fast rescue gut the rebound after a low, so this
# grid tries earlier meal boluses, firmer dosing, smaller rescues, faster noticing of a low and smaller meals.
# Grid 6, the default until 5 December, as overrides of today's defaults, so grids 7 and later stay reproducible.
GRID6_SETTING = {"mdi_timing": (-20, 45), "late_bolus_share": (0.0, 0.35), "low_notice": (0.15, 0.5),
                 "rescue_g_per_kg": (0.2, 0.45), "rescue_overtreat": (0.8, 1.5), "rescue_gut": False,
                 "insulin_types": False,
                 "generator": {"meal_scale": [0.75, 1.1], "bolus_delay_minutes": [-10.0, 20.0]}}
PREBOLUS7 = {"mdi_timing": (-30, 15), "late_bolus_share": (0.0, 0.2)}
RESCUE7 = {"rescue_g_per_kg": (0.15, 0.35), "rescue_overtreat": (0.7, 1.2)}
NOTICE7 = {"low_notice": (0.3, 0.8)}
BIAS7 = {"dose_bias": (1.1, 1.7)}
EARLY7 = {"bolus_delay_minutes": [-20.0, 10.0]}
GRID7 = {
    "grid6": {},
    "prebolus": {**PREBOLUS7, "generator": EARLY7},
    "bias_1.1_1.7": BIAS7,
    "prebolus_bias": {**PREBOLUS7, **BIAS7, "generator": EARLY7},
    "rescue_small": RESCUE7,
    "notice_fast": NOTICE7,
    "prebolus_rescue_notice": {**PREBOLUS7, **RESCUE7, **NOTICE7, "generator": EARLY7},
    "prebolus_rescue_notice_bias": {**PREBOLUS7, **RESCUE7, **NOTICE7, **BIAS7, "generator": EARLY7},
    "prebolus_rescue_notice_meals": {**PREBOLUS7, **RESCUE7, **NOTICE7,
                                     "generator": {**EARLY7, "meal_scale": [0.7, 1.0]}},
    "prebolus_rescue_notice_bias_count": {**PREBOLUS7, **RESCUE7, **NOTICE7, **BIAS7,
                                          "generator": {**EARLY7, "carb_count_sigma": [0.15, 0.50]}},
}
# Round 8 (6 December), run by synthetic.gpu.additions --arms behaviour:GRID8 on grid 7 with the rescue gut: how much
# of what people eat they log (meals, the generator's log_prob, and rescues) and whether they hold a correction while
# glucose still rises or soon after a meal. Scored as grid 7, plus the rise before a fair correction and the share of
# meal-like rises with carbohydrate logged.
WAIT8 = {"correction_wait_share": 0.7, "correction_wait_slope": 0.5, "correction_after_meal_min": 120.0}
WAIT8_FIRM = {"correction_wait_share": 0.9, "correction_wait_slope": 0.3, "correction_after_meal_min": 150.0}
LOG8 = {"generator": {"log_prob": [0.85, 1.0]}, "rescue_log_share": 0.8}
GRID8 = {
    "grid7": {},
    "log_meals_0.7_1.0": {"generator": {"log_prob": [0.7, 1.0]}},
    "log_meals_0.85_1.0": {"generator": {"log_prob": [0.85, 1.0]}},
    "log_rescues_0.8": {"rescue_log_share": 0.8},
    "wait": WAIT8,
    "wait_firm": WAIT8_FIRM,
    "log_both_wait": {**LOG8, **WAIT8},
    "log_both_wait_firm": {**LOG8, **WAIT8_FIRM},
}
# MetaboNet's training people with a week or more of sensor data, medians by delivery mode, computed 2026-12-02.
METABONET = {"loop": {"mean": 151, "tbr70": 0.023, "tbr54": 0.0036, "tar250": 0.055, "low_episodes_per_week": 6.4,
                      "high250_episodes_per_week": 7.5, "low_then_250_per_week": 0.9},
             "pump": {"mean": 161, "tbr70": 0.033, "tbr54": 0.0068, "tar250": 0.083, "low_episodes_per_week": 6.8,
                      "high250_episodes_per_week": 8.4, "low_then_250_per_week": 1.0},
             "mdi": {"mean": 164, "tbr70": 0.038, "tbr54": 0.0062, "tar250": 0.095, "low_episodes_per_week": 5.5,
                     "high250_episodes_per_week": 5.6, "low_then_250_per_week": 0.5}}
# The tails, read against how often Livia's own sensor sat at its floor and ceiling (her pump months).
for _m in METABONET.values():
    _m.update(at_floor_40=0.0007, at_ceiling_400=0.0012)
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


def _tuning(generator=None):
    """The generator's tuning of the check, with a grid entry's ``generator`` overrides on top."""
    t = LC.tuning()
    for k, v in (generator or {}).items():
        setattr(t, k, v)
    return t


def _base(job):
    index, seed, days, generator = job
    p = BT.plan(index, seed, _tuning(generator), days)
    p.rng_after_plan = None
    return p


def _life(job):
    p, life, days, seed, generator = job
    return BL.plan_life(p, _tuning(generator), life, days, seed)


def score(per, mode, targets=None):
    sel = [q for q in per if q["_mode"] == mode]
    # The tails are rare, so they are read as the share of the whole population's time, not a person's median.
    med = {m: float((np.nanmean if m in TAILS else np.nanmedian)([q.get(m, np.nan) for q in sel])) for m in SCORED}
    target = (targets or LC.LIVIA).get(mode)
    if not target:
        return med, None
    errs = [abs(np.log((med[m] + (1e-4 if m in TAILS else 1e-3)) / (target[m] + (1e-4 if m in TAILS else 1e-3))))
            for m in SCORED if m in target]
    return med, round(float(np.mean(errs)), 3)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--people", type=int, default=512)
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--settings", nargs="+", default=None)
    ap.add_argument("--grid", default="GRID", help="GRID (first round), GRID2 (low reaction delay), GRID3 (after the fixes), GRID4 (highs), GRID5 (meals, loop ceiling), GRID6 (tails).")
    ap.add_argument("--target", default="livia", choices=("livia", "metabonet"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "life_calibration.json"
    path = args.out / f"life_calibration_{args.grid.lower()}.json"
    report = json.loads(path.read_text()) if path.exists() else {"livia": LC.LIVIA}
    cache = {}
    for name in args.settings or list(globals()[args.grid]):
        if name in report:
            continue
        t0 = time.time()
        grid = globals()[args.grid]
        change = dict(grid[name])
        generator = change.pop("generator", None)
        key = json.dumps(generator, sort_keys=True)
        if key not in cache:          # the generator's plan is redrawn only when a setting changes the generator
            with ProcessPoolExecutor(args.workers) as ex:
                cache[key] = list(ex.map(_base, [(i, args.seed, args.days, generator) for i in range(args.people)],
                                         chunksize=16))
        plans = cache[key]
        life = replace(BL.Life.load(), **change)
        with ProcessPoolExecutor(args.workers) as ex:
            extras = list(ex.map(_life, [(p, life, args.days, args.seed, generator) for p in plans], chunksize=16))
        plans_s, extras = BL.fit_settings(plans, extras, life)
        out = BL.LifeBatch(plans_s, extras, _tuning(generator), life, args.days, "cuda", torch.float32,
                           compile=True).run()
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
                                    entry[m]["at_floor_40"], entry[m]["at_ceiling_400"],
                                    entry[m]["low_episodes_per_week"], entry[m]["out_of_bounds"])
                                for m in BL.MODE_NAMES.values()}), flush=True)


if __name__ == "__main__":
    main()
