"""Calibrate constrained response axes on 16 people, then freeze a paired audit."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
import polars as pl

from synthetic.hovorka_hybrid.calibrated import (
    calendar_v2, constrain_response, fit_treatment, make_integrator_v2, policy_array,
)
from synthetic.hovorka_hybrid.model import (
    STEPS, anchor_body, equilibrium_check, fit_profiles, initial_states, insulin_response, sensor_error,
)
from synthetic.hovorka_hybrid.screen import frame_from_result, matched_coverage_curve, meal_check, variability
from synthetic.py_mgipsim.capacity_probe import load_patients, upstream_commit
from synthetic.py_mgipsim.free_living_probe import calendar_separation, duplicate_screen
from synthetic.py_mgipsim.posterior import clean_json, runtime, summaries, two_sample
from synthetic.realism import compare, render_markdown
from synthetic.uva_padova.long_stay_probe import day_frame

# Frozen research grid: peripheral gain, insulin absorption time, meal time.
GRID = tuple(product((.25, .5, 1.), (.6, 1.), (.6, 1.)))
LOSS_SCALES = {"mean_glucose": 20., "cv": 7., "tir_70_180": 15., "tbr_70": 3., "tar_250": 10.,
    "mean_abs_step": 1., "meal_rise": 20., "tdd": 10., "basal_share": 15., "boluses_per_day": 5.,
    "within_daily_sd": 10.}


def save(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean_json(content), indent=2, allow_nan=False,
                               default=lambda x: str(x) if isinstance(x, Path) else x) + "\n", encoding="utf-8")


def fit_summary(frame):
    result = summaries(frame)
    glucose = frame["CGM"].to_numpy().reshape(-1, STEPS)
    qualified = np.isfinite(glucose).sum(axis=1) >= 200
    means = np.nanmean(glucose, axis=1)[qualified]
    result["within_daily_sd"] = float(np.std(means, ddof=1)) if len(means) >= 3 else np.nan
    return result


def fit_loss(target, predicted, repairs, invalid, clipping):
    terms = []
    for name, scale in LOSS_SCALES.items():
        a, b = target.get(name, np.nan), predicted.get(name, np.nan)
        if np.isfinite(a) and np.isfinite(b):
            z = abs((b - a) / scale)
            terms.append(z*z if z <= 2 else 4*z-4)
    if len(terms) < 7:
        return 1e6
    loss = float(np.mean(terms))
    if repairs > .001 or invalid > 0 or clipping > .01:
        loss += 20 + min(100, 100*(repairs + invalid + clipping))
    return loss


def simulate(rt, engine, patients, profiles, policies, day_fit, days, burn, seed):
    slow, logged, doses, actual = calendar_v2(profiles, policies, days+burn, seed, day_fit)
    noise = sensor_error(len(patients), slow.shape[1], seed+10000)  # unchanged sensor hypothesis
    effect, challenge = insulin_response(rt, patients)
    out = engine(initial_states(rt, patients), np.stack([p.parameters for p in patients]), slow, logged, doses,
        actual, noise, np.array([p.basal_units_per_hour for p in patients]), effect,
        np.array([p.target_mgdl for p in profiles]), policy_array(policies))
    frame, numerical = frame_from_result(patients, out, burn, seed)
    frame = frame.with_columns(pl.lit("SIM-Hovorka-Hybrid-v2").alias("source_file"))
    return frame, numerical, challenge, out, (slow, logged, doses, actual, noise)


def calibrate(rt, engine, anchored, profiles, policies, calibration, day_fit, seed):
    n = len(anchored)
    candidates, indices, constraints, failures = [], [], [], []
    for c, axes in enumerate(GRID):
        for j, p in enumerate(anchored):
            try:
                candidate, info = constrain_response(rt, p, axes, f"cal_{c:02}_{j:02}")
                candidates.append(candidate)
                indices.append((c, j))
                constraints.append(info)
            except ValueError as error:
                failures.append({"grid": c, "profile": j, "reason": str(error)})
    if not candidates:
        raise ValueError("All grid candidates failed the equilibrium constraint")
    slow, logged, doses, actual = calendar_v2(profiles, policies, 21, seed, day_fit)
    noise = sensor_error(n, slow.shape[1], seed+10000)
    js = [j for _, j in indices]
    effect, challenge = insulin_response(rt, candidates)
    output = engine(initial_states(rt, candidates), np.stack([p.parameters for p in candidates]),
        slow[js], logged[js], doses[js], actual[js], noise[js],
        np.array([p.basal_units_per_hour for p in candidates]), effect,
        np.array([profiles[j].target_mgdl for j in js]), policy_array([policies[j] for j in js]))
    frame, _ = frame_from_result(candidates, output, 7, seed)
    frames = {f["id"][0]: f for f in frame.partition_by("id", maintain_order=True)}
    targets = [fit_summary(f.head(14*STEPS)) for f in calibration]
    losses = np.full((len(GRID), n), 1e6)
    individual = []
    for i, ((c, j), patient, constraint) in enumerate(zip(indices, candidates, constraints, strict=True)):
        predicted = fit_summary(frames[patient.name])
        loss = fit_loss(targets[j], predicted, output[5][i], output[6][i], output[7][i])
        loss += .05 * float(np.sum(np.log(np.array(GRID[c]))**2))
        losses[c, j] = loss
        individual.append({"grid": c, "profile": j, "loss": loss, "constraint": constraint,
            "predicted": predicted, "target": targets[j], "repair_fraction": output[5][i],
            "invalid_fraction": output[6][i], "clip_fraction": output[7][i]})
    global_choice = int(np.argmin(losses.mean(axis=1)))
    # Weak shrinkage toward the cohort's best grid point, without fitting extra axes.
    distance = np.sum((np.log(np.array(GRID)) - np.log(np.array(GRID[global_choice])))**2, axis=1)
    objective = losses + .1*distance[:, None]
    choices = np.argmin(objective, axis=0)
    if np.any(losses[choices, np.arange(n)] >= 1e6):
        raise ValueError("A clinical profile has no feasible grid candidate; do not silently omit it")
    diagnostics = []
    for j, c in enumerate(choices):
        ordered = np.sort(objective[:, j])
        diagnostics.append({"source_id": profiles[j].source_id, "grid": int(c), "axes": GRID[c],
            "loss": losses[c, j], "penalized_loss": objective[c, j],
            "runner_up_gap": ordered[1]-ordered[0],
            "grid_points_within_0_1": int(np.sum(objective[:, j] <= ordered[0]+.1))})
    print("Calibration complete: global axes", GRID[global_choice], "profile choices", choices.tolist(), flush=True)
    return choices, {"grid": GRID, "loss_scales": LOSS_SCALES, "global_grid": global_choice,
        "global_axes": GRID[global_choice], "mean_loss_by_grid": losses.mean(axis=1),
        "fitting_days": 14, "simulation_days": 14, "simulation_burn_days": 7,
        "seed": seed, "sensor_sd_mgdl": 5., "candidates": len(candidates), "constraint_failures": failures,
        "challenge": challenge, "profile_selections": diagnostics, "candidate_results": individual,
        "warning": "Penalized finite-grid distribution matching, not parameter identification or posterior inference"}


def audit_record(real, frame, numerical, reference_metrics, real_variability, seed):
    rows, passed = compare(reference_metrics, [summaries(f) for f in frame.partition_by("id", maintain_order=True)])
    var = variability(frame)
    return {"rows": frame.height, "numerical": numerical,
        "realism_gate": {"passed": passed, "metrics_passed": sum(r["key"] and r["inside"] for r in rows), "rows": rows},
        "variability": var, "hierarchy_ratios": {k: var[k]/real_variability[k] for k in ("within_sd", "between_sd", "within_tar_sd")},
        "c2st": two_sample(real, frame, seed), "duplicate_days": duplicate_screen(frame),
        "matched_prefix_tail_coverage": matched_coverage_curve(day_frame(frame), seed)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=Path("data/cache/py-mgipsim"))
    parser.add_argument("--real-cache", type=Path, default=Path("data/cache/hovorka_posterior_real_v1.parquet"))
    parser.add_argument("--output", type=Path, default=Path("data/output/hovorka_hybrid_v2"))
    parser.add_argument("--days", type=int, default=45)
    parser.add_argument("--patients", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261028)
    args = parser.parse_args()
    if not 30 <= args.days <= 60 or args.patients < 16:
        parser.error("Need 30-60 days and >=16 composed records")
    if (args.output/"result.json").exists():
        parser.error("Completed experiment already exists; use a new output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    selection = json.loads(args.real_cache.with_suffix(".json").read_text(encoding="utf-8"))
    lookup = {f["id"][0]: f.sort("date") for f in pl.read_parquet(args.real_cache).partition_by("id", maintain_order=True)}
    ids = selection["selected_ids"]
    calibration = [lookup[uid] for uid in ids[:16]]
    profiles, day_fit = fit_profiles(calibration)
    policies, policy_fit = fit_treatment(calibration, profiles)
    rt = runtime(args.upstream)
    engine = make_integrator_v2(rt.model.model)
    bodies = load_patients(args.upstream)
    template_indices = np.resize(np.random.default_rng(args.seed).permutation(len(bodies)), args.patients)
    anchored, anchor_metadata = [], []
    for i in range(args.patients):
        p, info = anchor_body(rt.model, bodies[template_indices[i]], profiles[i % 16], f"v2_{i:03}")
        anchored.append(p)
        anchor_metadata.append(info)
    print("Fitting 12 constrained candidates per calibration profile; no audit data in objective", flush=True)
    choices, fit = calibrate(rt, engine, anchored[:16], profiles, policies, calibration, day_fit, args.seed+101)
    save(args.output/"calibration.json", fit)
    patients, constraints = [], []
    for i, p in enumerate(anchored):
        patient, info = constrain_response(rt, p, GRID[choices[i % 16]])
        patients.append(patient)
        constraints.append(info)
    equilibrium = equilibrium_check(rt, patients)
    if not equilibrium["passed"]:
        raise ValueError("Selected population failed equilibrium")
    # Fit is already frozen. Later weeks check distribution transfer, not a forecast.
    held = [f.slice(14*STEPS, 14*STEPS) for f in calibration]
    held_frame, held_num, _, _, _ = simulate(rt, engine, patients[:16], profiles, policies, day_fit,
                                           14, 7, args.seed+503)
    held_rows, held_pass = compare([summaries(f) for f in held], [summaries(f) for f in held_frame.partition_by("id", maintain_order=True)])
    held_result = {"realism_gate": {"passed": held_pass, "metrics_passed": sum(r["key"] and r["inside"] for r in held_rows), "rows": held_rows},
        "real_variability": variability(pl.concat(held)), "synthetic_variability": variability(held_frame),
        "numerical": held_num, "warning": "Weeks 3-4 of calibration people; independent synthetic calendar, distribution check only, not event replay or forecasting"}
    save(args.output/"held_weeks.json", held_result)
    manifest = {"version": 2, "settings": vars(args), "upstream_commit": upstream_commit(args.upstream),
        "calibration_ids": ids[:16], "audit_ids": ids[16:], "day_fit": day_fit, "policy_fit": policy_fit,
        "clinical_profiles": [asdict(p) for p in profiles], "treatment_profiles": [asdict(p) for p in policies],
        "anchor_metadata": anchor_metadata, "selected_constraints": constraints,
        "calibration": fit, "equilibrium": equilibrium,
        "fixed_settings": {"sensor_sd_mgdl": 5, "sensor_phi": .85, "physiological_drift": False,
            "exercise": "rest only", "correction_gain": .6, "correction_threshold_mgdl": 180,
            "dose_quantum_u": .05, "rescue_grams": 12, "suspend_basal_below_mgdl": 75,
            "day_multiplier": "exact stationary clipped-lognormal expectation normalization"},
        "scope": "16 clinical profiles, 20 template bodies; distributional calibration, not a newly validated population"}
    save(args.output/"manifest.json", manifest)
    # Compute development-audit metrics only after all choices/settings are saved.
    audit = [lookup[uid].head(args.days*STEPS) for uid in ids[16:]]
    if len(audit) != 64 or any(f.height != args.days*STEPS for f in audit):
        raise ValueError("Expected frozen 64-person reference with requested duration")
    real = pl.concat(audit)
    real_var, real_metrics = variability(real), [summaries(f) for f in audit]
    selected_profiles = [profiles[i % 16] for i in range(args.patients)]
    selected_policies = [policies[i % 16] for i in range(args.patients)]
    arms, first = {}, {}
    for j, seed in enumerate((args.seed+7, args.seed+29)):
        for name, cohort in (("policy_only", anchored), ("calibrated_core", patients)):
            print(f"Auditing {name}, calendar {j+1}", flush=True)
            frame, numerical, challenge, output, inputs = simulate(rt, engine, cohort, selected_profiles,
                selected_policies, day_fit, args.days, 7, seed)
            frame.write_parquet(args.output/f"{name}_calendar_{j+1}.parquet")
            record = audit_record(real, frame, numerical, real_metrics, real_var, args.seed)
            record["insulin_challenge"] = challenge
            record["meal_challenge"] = meal_check(rt, cohort)
            record["event_budgets"] = {"actual_food_g_day": inputs[3][:, 7*STEPS:].sum(axis=1)/args.days,
                "logged_food_g_day_excluding_rescue": inputs[1][:, 7*STEPS:].sum(axis=1)/args.days,
                "planned_meal_bolus_u_day": inputs[2][:, 7*STEPS:].sum(axis=1)/args.days}
            arms.setdefault(name, []).append(record)
            if j == 0:
                first[name] = frame
            else:
                record["second_calendar_separation"] = calendar_separation(day_frame(first[name]), day_frame(frame), args.seed)
            save(args.output/f"{name}_calendar_{j+1}.json", record)
            (args.output/f"{name}_calendar_{j+1}_realism.md").write_text(
                render_markdown(record["realism_gate"]["rows"], record["realism_gate"]["passed"]), encoding="utf-8")
            print(json.dumps({"arm": name, "calendar": j+1, "gate": record["realism_gate"]["metrics_passed"],
                "accepted": numerical["accepted_people"], "clip": numerical["sensor_clipped_fraction"],
                "within_sd": record["variability"]["within_sd"], "between_sd": record["variability"]["between_sd"],
                "auc": record["c2st"]["mean_auc"]}), flush=True)
    result = {"manifest": manifest, "held_weeks": held_result, "real_variability": real_var, "arms": arms,
        "attempted_rows": sum(a["rows"] for aa in arms.values() for a in aa), "elapsed_seconds": time.perf_counter()-started,
        "audit_status": "64 development people reused across earlier screens; not fresh final confirmation",
        "decision": "Research screen; no useful row capacity or forecasting gain credited"}
    save(args.output/"result.json", result)
    print("Saved", args.output/"result.json", flush=True)


if __name__ == "__main__":
    main()
