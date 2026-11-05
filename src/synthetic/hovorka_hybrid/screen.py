"""Frozen first screen of an equilibrium-anchored extended-Hovorka composition."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import polars as pl

from synthetic.hovorka_hybrid.model import (
    MGDL, MMOL_PER_GRAM, STEPS, anchor_body, calendar, equilibrium_check,
    fit_profiles, initial_states, insulin_response, make_integrator, sensor_error,
)
from synthetic.py_mgipsim.capacity_probe import load_patients, upstream_commit
from synthetic.py_mgipsim.free_living_probe import calendar_separation, duplicate_screen
from synthetic.py_mgipsim.posterior import clean_json, run, runtime, summaries, two_sample
from synthetic.realism import KEY_METRICS, compare, render_markdown
from synthetic.uva_padova.long_stay_probe import day_frame, spread


def frame_from_result(patients, output, burn_days, calendar_seed):
    observed, clean, basal, bolus, carbs = output[:5]
    offset = burn_days * STEPS
    n = observed.shape[1] - offset
    dates = np.datetime64("2021-01-01", "us") + np.arange(n) * np.timedelta64(5, "m")
    frames = []
    for i, p in enumerate(patients):
        frames.append(pl.DataFrame({"id": [p.name] * n, "date": dates,
            "CGM": observed[i, offset:], "basal": basal[i, offset:],
            "bolus": bolus[i, offset:], "carbs": carbs[i, offset:],
            "source_file": ["SIM-Hovorka-Hybrid-v1"] * n}))
    return pl.concat(frames), {"calendar_seed": calendar_seed,
        "physiology_clean_mean_glucose": float(np.mean(clean[:, offset:])),
        "repair_fraction_per_person": output[5], "invalid_step_fraction_per_person": output[6],
        "sensor_clipped_fraction_per_person": output[7], "rescue_count_including_burn_per_person": output[8],
        "accepted_people": int(np.sum((output[5] <= .001) & (output[6] == 0) & (output[7] <= .01))),
        "attempted_people": len(patients), "median_repair_fraction": float(np.median(output[5])),
        "max_repair_fraction": float(np.max(output[5])), "sensor_clipped_fraction": float(np.mean(output[7])),
        "qualification_rule": "All states finite/nonnegative, <=0.1% RK-stage Q1 repairs, <=1% CGM clipping per person; includes burn-in"}


def variability(frame):
    raw = spread(day_frame(frame))
    # Do not carry the old helper's ratios against a different real population.
    return {k: raw[k] for k in ("n_people", "between_sd", "within_sd", "within_tar_sd", "within_tbr_sd",
                               "lag1", "lag7", "block14") if k in raw}


def matched_coverage_curve(days, seed, sample_days=10):
    """Fixed 10-vs-10 prefix/tail comparisons; coverage diagnostic, not row capacity."""
    from synthetic.uva_padova.long_stay_probe import _energy, _floor
    rng = np.random.default_rng(seed)
    records = []
    for length in (10, 14, 21, 30):
        ratios = []
        for f in days.partition_by("id", maintain_order=True):
            a = f.select("mean_g", "tbr70", "tar250").to_numpy()
            if len(a) < length + sample_days:
                continue
            floor = _floor(a, sample_days)
            if not np.isfinite(floor) or floor <= 0:
                continue
            ratios.append(float(np.median([
                _energy(a[rng.choice(length, sample_days, replace=False)], a[-sample_days:]) / floor
                for _ in range(6)])))
        if ratios:
            records.append({"prefix_pool_days": length, "sample_days_each": sample_days,
                "median_ratio_to_floor": float(np.median(ratios)), "people": len(ratios)})
    return {"curve": records, "warning": "Equal sample sizes; no confidence bounds or useful-day ceiling inferred."}


def solver_check(rt, integrate, patient, initial):
    # Matched meal+small insulin pulse; fixed dosing, no rescue or sensor effects.
    slow = np.zeros((1, STEPS))
    slow[0, 72:75] = 40 * MMOL_PER_GRAM / 15
    doses = np.zeros_like(slow)
    doses[0, 69] = .25
    basal = np.array([patient.basal_units_per_hour])
    params = patient.parameters[None]
    args = (initial, params, slow, np.zeros_like(slow), doses, np.zeros_like(slow),
            basal, np.array([50.]), np.array([120.]), False)
    current = integrate(*args, 1., False)
    fine = integrate(*args, .5, False)
    forcing = np.zeros((1, 5, 1440))
    forcing[:, 1] = np.repeat(slow, 5, axis=1)
    forcing[:, 2] = params[:, 15, None]
    forcing[:, 3] = basal[:, None] * 1000 / 60
    forcing[:, 3, ::5] += doses * 1000
    expected, _, _ = run(rt, [patient], forcing, np.zeros((1, 1, 2)))
    error = float(np.max(np.abs(current[1] - expected)))
    half_error = float(np.max(np.abs(current[1] - fine[1])))
    if not np.isfinite(error) or error > 1e-7 or not np.isfinite(half_error) or half_error > .1:
        raise AssertionError(f"Solver check failed: reference={error}, half-step={half_error}")
    return {"matched_prior_compiled_RK4_error_mgdl": error, "half_minute_step_error_mgdl": half_error,
            "passed": True, "scenario": "40g meal plus 0.25U pulse, fixed basal, no sensor/rescue"}


def meal_check(rt, patients):
    n = len(patients)
    u = np.zeros((n, 5, 1440))
    for i, p in enumerate(patients):
        u[i, 2] = p.parameters[15]
        u[i, 3] = p.basal_units_per_hour * 1000 / 60
    fasting, _, _ = run(rt, patients, u, np.zeros((n, 1, 2)))
    u[:, 1, 360:375] = 40 * MMOL_PER_GRAM / 15
    meal, repair, invalid = run(rt, patients, u, np.zeros((n, 1, 2)))
    delta = meal[:, 72:] - fasting[:, 72:]
    peak = np.max(delta, axis=1)
    area = np.maximum(delta, 0).sum(axis=1) * 5
    return {"grams": 40, "peak_rise_mgdl": peak, "incremental_auc_mgdl_min": area,
            "meal_direction_pass": int(np.sum(peak > 5)),
            "numerically_valid": int(np.sum((repair <= .001) & (invalid == 0))), "people": n}


def response_geometry(features):
    scale = features.std(axis=0)
    z = (features - features.mean(axis=0)) / np.where(scale > 1e-9, scale, 1.)
    eigen = np.linalg.svd(z, compute_uv=False)**2
    return {"features": ["meal_peak", "meal_auc", "insulin_drop_per_u"],
        "matrix_rank": int(np.linalg.matrix_rank(z)),
        "participation_ratio": float(eigen.sum()**2 / np.sum(eigen**2)),
        "warning": "Three-feature response geometry only; not a count of independent physiologies or usable rows"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=Path("data/cache/py-mgipsim"))
    parser.add_argument("--real-cache", type=Path, default=Path("data/cache/hovorka_posterior_real_v1.parquet"))
    parser.add_argument("--output", type=Path, default=Path("data/output/hovorka_hybrid_v1"))
    parser.add_argument("--patients", type=int, default=32)
    parser.add_argument("--days", type=int, default=45)
    parser.add_argument("--burn-days", type=int, default=7)
    parser.add_argument("--seed", type=int, default=20261028)
    args = parser.parse_args()
    if args.patients < 3 or not 30 <= args.days <= 60 or args.burn_days < 1:
        parser.error("Need >=3 patients, 30-60 scored days and >=1 burn-in day")
    started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    selection = json.loads(args.real_cache.with_suffix(".json").read_text(encoding="utf-8"))
    cached = pl.read_parquet(args.real_cache)
    lookup = {p["id"][0]: p.sort("date") for p in cached.partition_by("id", maintain_order=True)}
    ids = selection["selected_ids"]
    calibration = [lookup[uid] for uid in ids[:16]]
    audit = [lookup[uid].head(args.days * STEPS) for uid in ids[16:]]
    if any(f.height != args.days * STEPS for f in audit) or len(audit) != 64:
        raise ValueError("Expected frozen 16-calibration/64-audit cache with requested duration")
    profiles, day_fit = fit_profiles(calibration)
    rt = runtime(args.upstream)
    bodies = load_patients(args.upstream)
    rng = np.random.default_rng(args.seed)
    template_indices = np.resize(rng.permutation(len(bodies)), args.patients)
    patients, metadata, chosen_profiles = [], [], []
    for i in range(args.patients):
        profile = profiles[i % len(profiles)]
        p, info = anchor_body(rt.model, bodies[template_indices[i]], profile, f"hybrid_{i:03}")
        patients.append(p)
        metadata.append(info)
        chosen_profiles.append(profile)
    equilibrium = equilibrium_check(rt, patients)
    if not equilibrium["passed"]:
        raise ValueError(f"Anchored equilibrium failed: {equilibrium}")
    initial = initial_states(rt, patients)
    integrate = make_integrator(rt.model.model)
    solver = solver_check(rt, integrate, patients[0], initial[:1])
    effect, insulin = insulin_response(rt, patients)
    meals = meal_check(rt, patients)
    fingerprints = np.column_stack([meals["peak_rise_mgdl"], meals["incremental_auc_mgdl_min"], insulin["glucose_drop_per_u"]])
    geometry = response_geometry(fingerprints)
    real = pl.concat(audit)
    real_variability = variability(real)
    real_summaries = [summaries(f) for f in audit]
    manifest = {"version": 1, "settings": vars(args), "upstream_commit": upstream_commit(args.upstream),
        "upstream_license": "External GPL-3.0 checkout; equations called, not vendored",
        "calibration_ids": ids[:16], "audit_ids": ids[16:], "day_process_fit": day_fit,
        "clinical_profiles": [asdict(p) for p in profiles], "patients": metadata,
        "equilibrium": equilibrium, "solver": solver, "insulin_challenge": insulin, "meal_challenge": meals,
        "response_geometry_three_features": geometry,
        "fixed_assumptions": {"physiological_drift": False, "exercise": "rest only",
            "meal_count_per_day": 3, "meal_bolus_missing_probability": .12, "meal_dose_fraction": .85,
            "counting_log_sd": .15, "sensor_stationary_sd_mgdl": 5, "sensor_phi": .85,
            "rescue_grams": 12, "rescue_min_gap_minutes": 20, "feedback_gain": .35,
            "policy_target": "calibration-person observed CGM p35, clipped 100-160; not known clinical targets"},
        "scope": "Fixed-template clinical composition, not a fitted posterior or newly qualified physiological population"}
    # Save frozen assumptions before observing either arm's audit results.
    def save(path, content):
        def paths(x):
            if isinstance(x, Path): return str(x)
            raise TypeError(type(x).__name__)
        path.write_text(json.dumps(clean_json(content), indent=2, allow_nan=False, default=paths) + "\n", encoding="utf-8")
    save(args.output / "manifest.json", manifest)
    arms, first_frames = {}, {}
    for calendar_index, seed in enumerate((args.seed + 7, args.seed + 29)):
        slow, logged, doses, actual = calendar(chosen_profiles, patients, args.days + args.burn_days, seed, day_fit)
        noise = sensor_error(len(patients), slow.shape[1], seed + 10000)
        targets = np.array([p.target_mgdl for p in chosen_profiles])
        basal = np.array([p.basal_units_per_hour for p in patients])
        for name, feedback in (("fixed_basal", False), ("feedback_basal", True)):
            print(f"Simulating {name}, calendar {calendar_index+1}: {len(patients)} people x {args.days} scored days", flush=True)
            output = integrate(initial, np.stack([p.parameters for p in patients]), slow, logged, doses, noise,
                               basal, effect, targets, feedback)
            frame, numerical = frame_from_result(patients, output, args.burn_days, seed)
            frame.write_parquet(args.output / f"{name}_calendar_{calendar_index+1}.parquet")
            rows, passed = compare(real_summaries, [summaries(f) for f in frame.partition_by("id", maintain_order=True)])
            var = variability(frame)
            record = {"numerical": numerical, "rows": frame.height,
                "event_budgets": {
                    "actual_meal_g_day_per_person": actual[:, args.burn_days*STEPS:].sum(axis=1) / args.days,
                    "logged_meal_g_day_per_person_excluding_rescue": logged[:, args.burn_days*STEPS:].sum(axis=1) / args.days,
                    "planned_meal_bolus_u_day_per_person": doses[:, args.burn_days*STEPS:].sum(axis=1) / args.days},
                "realism_gate": {"passed": passed, "metrics_passed": sum(r["key"] and r["inside"] for r in rows), "rows": rows},
                "variability": var,
                "hierarchy_ratios": {k: var[k] / real_variability[k] for k in ("within_sd", "between_sd", "within_tar_sd")},
                "c2st": two_sample(real, frame, args.seed),
                "matched_prefix_tail_coverage": matched_coverage_curve(day_frame(frame), args.seed),
                "duplicate_days": duplicate_screen(frame)}
            arms.setdefault(name, []).append(record)
            (args.output / f"{name}_calendar_{calendar_index+1}_realism.md").write_text(render_markdown(rows, passed), encoding="utf-8")
            if calendar_index == 0:
                first_frames[name] = frame
            else:
                record["second_calendar_separation"] = calendar_separation(day_frame(first_frames[name]), day_frame(frame), args.seed)
            save(args.output / f"{name}_calendar_{calendar_index+1}.json", record)
            print(json.dumps({"arm": name, "calendar": calendar_index+1, "gate": record["realism_gate"]["metrics_passed"],
                "accepted": numerical["accepted_people"], "clipping": numerical["sensor_clipped_fraction"],
                "within_sd": var["within_sd"], "between_sd": var["between_sd"], "c2st_auc": record["c2st"]["mean_auc"]}), flush=True)
    result = {"manifest": manifest, "real_variability": real_variability, "arms": arms,
        "attempted_rows": sum(a["rows"] for records in arms.values() for a in records),
        "elapsed_seconds": time.perf_counter() - started,
        "decision": "First research screen only: no forecasting utility or train-sized capacity established",
        "audit_status": "64 disjoint-from-calibration people reused in earlier exploratory screens; not fresh final confirmation",
        "auxiliary_reference": "AI-ready groups remain separate and are not used to make a T1 realism pass easier"}
    save(args.output / "result.json", result)
    print(f"Saved {args.output / 'result.json'}", flush=True)


if __name__ == "__main__":
    main()
