#!/usr/bin/env python3
"""Check the GPU behaviour layer (``synthetic.gpu.generator_behaviour``) against the generator's own CPU loop, person by person.

Two steps, as the module's docstring explains:

1. **original:** ``cpu_run(mode="original")`` must give exactly the readings of ``glucose_synthetic``'s
   ``simulate_person`` for the same person. This proves the plan and the copied loop are the generator's.
2. **tape:** ``cpu_run(mode="tape")`` and the GPU batch take the same coin flips and the same sensor noise. They
   should agree to the integrator's error, until a reading near a threshold lands on the other side. Reported per
   person: the largest noise-free glucose error before the first decision that differs, the minute of that first
   difference (or none), and the person's mean glucose and time below 70 and above 250 on both sides, which is
   what a realism calibration reads.

Two settings are checked: the generator's defaults (every drift off), and a drift setting that switches on the
circadian production swing, illness, exercise, infusion-site changes and the insulin-need drift, so every path of
the plan is exercised. People are chosen to cover the loop with and without automatic boluses, people without a
loop, and children, who go lowest.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from synthetic.gpu import generator_behaviour as BT
from synthetic.generators import uva_padova as up

DRIFTS = dict(egp_circadian=0.1, illness_per_30d=6.0, illness_target=15.0, exercise_per_week=[2.0, 4.0],
              site_ka_log_sd=0.2, need_target_sd=8.0, need_basal_log_sd=0.1, cycle_28_amplitude=6.0)


def tuning_for(name):
    t = up.Tuning.from_json(None)
    if name == "drifts":
        for k, v in DRIFTS.items():
            setattr(t, k, v)
    return t


def summary(g):
    g = np.asarray(g, float)
    return {"mean": round(float(np.nanmean(g)), 2), "tbr70": round(float(np.nanmean(g < 70)), 4),
            "tar250": round(float(np.nanmean(g > 250)), 4)}


def first_difference(a, b):
    """First 5-minute step where the insulin given differs by more than 1e-4 U or the carbs eaten differ at all: a
    decision that differs (float32 rounding alone moves the loop's basal by about 1e-7 U)."""
    d = (np.abs(a["ins"] - b["ins"]) > 1e-4) | (np.abs(a["carb"] - b["carb"]) > 1e-6)
    return int(np.argmax(d)) if d.any() else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--people", type=int, nargs="+", default=list(range(12)))
    ap.add_argument("--days", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--settings", nargs="+", default=["default", "drifts"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bench", type=int, nargs="*", default=[], help="Also time this many lanes for --days on the GPU.")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"people": args.people, "days": args.days, "rows": []}
    for setting in args.settings:
        tun = tuning_for(setting)
        plans, cpu = [], []
        for i in args.people:
            t0 = time.time()
            p = BT.plan(i, args.seed, tun, args.days)
            gen = up.simulate_person(p.params_series.copy(), p.quest, p.person, tun, args.days, p.sim_seed)
            orig = BT.cpu_run(BT.plan(i, args.seed, tun, args.days), tun, args.days, mode="original")
            exact = float(np.nanmax(np.abs(orig["cgm"] - gen["cgm"])))
            tape = BT.cpu_run(p, tun, args.days, mode="tape")
            plans.append(p); cpu.append((tape, exact, time.time() - t0))
            print(json.dumps({"setting": setting, "person": i, "original_vs_generator_max_abs": exact,
                              "cpu_seconds": round(time.time() - t0, 1)}), flush=True)
        for dtype in (torch.float64, torch.float32):
            t0 = time.time()
            out = BT.Batch(plans, tun, args.days, args.device, dtype).run()
            out = {k: v.double().cpu().numpy() for k, v in out.items()}
            sec = time.time() - t0
            for b, (p, (tape, exact, _)) in enumerate(zip(plans, cpu)):
                gpu = {k: v[b] for k, v in out.items()}
                fd = first_difference(tape, gpu)
                upto = slice(None) if fd is None else slice(0, fd + 1)
                row = {"setting": setting, "dtype": str(dtype).split(".")[-1], "person": p.index, "loop": p.loop,
                       "autobolus": p.autobolus_share > 0, "group": p.person.base_name.split("#")[0],
                       "original_equals_generator": exact == 0.0, "original_vs_generator_max_abs": exact,
                       "gsub_max_err_before_first_difference": round(float(np.nanmax(np.abs(tape["gsub"][upto] - gpu["gsub"][upto]))), 5),
                       "first_differing_step": fd,
                       "cpu": summary(tape["cgm"]), "gpu": summary(gpu["cgm"]),
                       "cpu_insulin_u": round(float(tape["ins"].sum()), 2), "gpu_insulin_u": round(float(gpu["ins"].sum()), 2),
                       "cpu_carbs_g": round(float(tape["carb"].sum()), 1), "gpu_carbs_g": round(float(gpu["carb"].sum()), 1)}
                report["rows"].append(row)
                print(json.dumps(row), flush=True)
            print(json.dumps({"setting": setting, "dtype": str(dtype), "gpu_seconds": round(sec, 1)}), flush=True)
        if args.bench and args.device == "cuda":
            for lanes in args.bench:
                many = [plans[k % len(plans)] for k in range(lanes)]
                torch.cuda.synchronize(); t0 = time.time()
                BT.Batch(many, tun, args.days, args.device, torch.float32, compile=True).run()
                torch.cuda.synchronize(); sec = time.time() - t0
                b = {"setting": setting, "bench_lanes": lanes, "days": args.days, "seconds": round(sec, 1),
                     "person_days_per_second": round(lanes * args.days / sec, 1)}
                report.setdefault("bench", []).append(b)
                print(json.dumps(b), flush=True)
    (args.out / "behaviour_check.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
