"""Joint template/profile fitting and robust population screening (V3).

No response multiplier is transferred to an unfitted template. Candidate fits
and rejection reasons are retained; calibration never reads the audit summaries.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
import polars as pl
from scipy.signal import lfilter

from synthetic.hovorka_hybrid.calibrated import (
    calendar_v2, constrain_response, fit_treatment, make_integrator_v2, policy_array,
)
from synthetic.hovorka_hybrid.model import (
    STEPS, anchor_body, equilibrium_check, fit_profiles, initial_states, insulin_response,
)
from synthetic.hovorka_hybrid.screen import frame_from_result, meal_check, variability
from synthetic.hovorka_hybrid.screen_v2 import audit_record, fit_loss, fit_summary, save
from synthetic.py_mgipsim.capacity_probe import load_patients, upstream_commit
from synthetic.py_mgipsim.free_living_probe import calendar_separation
from synthetic.py_mgipsim.posterior import runtime, summaries
from synthetic.realism import compare
from synthetic.uva_padova.long_stay_probe import day_frame

GRID = tuple(product((.125, .25, .5, 1.), (.4, .6, 1.), (.4, .6, 1.)))
SHIFTS = (0, 16, 4, 8, 12, 2)


def proposed_pairs(seed, profiles=16, templates=20):
    permutation = np.random.default_rng(seed).permutation(templates)
    return [(j, int(permutation[(j+shift) % templates])) for shift in SHIFTS for j in range(profiles)]


def record_inputs(profiles, policies, pairs, days, seed, day_fit):
    """Record-local streams: subsets, batching and pool growth preserve old inputs."""
    rows = [[] for _ in range(5)]
    for profile_index, body_index in pairs:
        event_seed, noise_seed = np.random.SeedSequence([seed, profile_index, body_index]).generate_state(2)
        values = calendar_v2([profiles[profile_index]], [policies[profile_index]], days, int(event_seed), day_fit)
        for dest, value in zip(rows[:4], values, strict=True):
            dest.append(value[0])
        rng = np.random.default_rng(int(noise_seed))
        innovations = rng.normal(0, 5*np.sqrt(1-.85**2), days*STEPS)
        innovations[0] /= np.sqrt(1-.85**2)
        rows[4].append(lfilter([1.], [1., -.85], innovations))
    return tuple(np.stack(r) for r in rows)


def numerical_mask(repair, invalid, clipping):
    repair, invalid, clipping = map(np.asarray, (repair, invalid, clipping))
    return (np.isfinite(repair) & np.isfinite(invalid) & np.isfinite(clipping)
            & (repair <= .001) & (invalid == 0) & (clipping <= .01))


def choose_robust(losses, feasible, axes=GRID):
    """Hard feasibility on every calibration calendar, then regularized fit loss."""
    losses, feasible = np.asarray(losses), np.asarray(feasible)
    valid = feasible.all(axis=0) & np.isfinite(losses).all(axis=0)
    penalty = .05*np.sum(np.log(np.asarray(axes))**2, axis=1)
    objective = losses.mean(axis=0) + .25*losses.max(axis=0) + penalty
    objective[~valid] = np.inf
    if not valid.any():
        return None, {"feasible_candidates": 0}
    order = np.argsort(objective)
    best = int(order[0])
    finite = objective[valid]
    return best, {"feasible_candidates": int(valid.sum()), "objective": float(objective[best]),
        "near_ties_within_0_1": int(np.sum(finite <= objective[best]+.1)),
        "runner_up_gap": float(objective[order[1]]-objective[best]) if len(finite)>1 else None}


def balanced_selection(selections, n_profiles):
    """Freeze equal profile quotas from calibration alone; no audit filtering."""
    groups = [[s for s in selections if s["profile_index"]==j and s["grid"] is not None] for j in range(n_profiles)]
    quota = min(map(len, groups))
    if quota == 0:
        return [], {"quota_per_profile": 0, "feasible_per_profile": list(map(len, groups)),
                    "warning": "At least one clinical profile has no feasible configuration; broad cohort not supported"}
    chosen = [s for g in groups for s in sorted(g, key=lambda x: (x["objective"], x["pair_index"]))[:quota]]
    return sorted(chosen, key=lambda x: x["pair_index"]), {"quota_per_profile": quota,
        "feasible_per_profile": list(map(len, groups)), "selected": len(chosen),
        "rule": "Equal clinical-profile quota; lowest calibration objective within each profile"}


def execute(rt, engine, patients, profiles, policies, pairs, bank):
    slow, logged, doses, actual, noise = bank
    effect, challenge = insulin_response(rt, patients)
    out = engine(initial_states(rt, patients), np.stack([p.parameters for p in patients]),
        slow, logged, doses, actual, noise, np.array([p.basal_units_per_hour for p in patients]),
        effect, np.array([profiles[j].target_mgdl for j, _ in pairs]),
        policy_array([policies[j] for j, _ in pairs]))
    return out, challenge


def fit_batch(rt, engine, bodies, profiles, policies, calibration, day_fit, pairs, offset, seeds, input_transform=None):
    candidates, indices, constraints, rejected = [], [], [], []
    for local, (j, b) in enumerate(pairs):
        anchored, _ = anchor_body(rt.model, bodies[b], profiles[j], f"joint_{offset+local:03}")
        for k, axes in enumerate(GRID):
            try:
                candidate, info = constrain_response(rt, anchored, axes, f"fit_{local:02}_{k:02}")
                candidates.append(candidate)
                indices.append((local, k))
                constraints.append(info)
            except ValueError as error:
                rejected.append({"pair_index": offset+local, "grid": k, "reason": str(error)})
    losses = np.full((len(seeds), len(pairs), len(GRID)), np.inf)
    feasible = np.zeros_like(losses, dtype=bool)
    rows = []
    if not candidates:
        return {"selections": [{"pair_index": offset+i, "profile_index": j, "body_index": b,
            "grid": None, "axes": None, "feasible_candidates": 0} for i, (j, b) in enumerate(pairs)],
            "candidate_results": [], "constraint_rejections": rejected}
    targets = [fit_summary(calibration[j].head(14*STEPS)) for j, _ in pairs]
    mapped_pairs = [pairs[local] for local, _ in indices]
    for draw, seed in enumerate(seeds):
        bank = record_inputs(profiles, policies, pairs, 21, seed, day_fit)
        if input_transform is not None:
            bank = input_transform(bank, pairs, seed)
        expanded = tuple(a[[local for local, _ in indices]] for a in bank)
        out, _ = execute(rt, engine, candidates, profiles, policies, mapped_pairs, expanded)
        frame, _ = frame_from_result(candidates, out, 7, seed)
        lookup = {p["id"][0]: p for p in frame.partition_by("id", maintain_order=True)}
        valid = numerical_mask(out[5], out[6], out[7])
        for i, ((local, k), patient, constraint) in enumerate(zip(indices, candidates, constraints, strict=True)):
            predicted = fit_summary(lookup[patient.name])
            loss = fit_loss(targets[local], predicted, out[5][i], out[6][i], out[7][i])
            losses[draw, local, k], feasible[draw, local, k] = loss, valid[i]
            rows.append({"pair_index": offset+local, "grid": k, "calendar": draw,
                "loss": loss, "feasible": bool(valid[i]), "repair": out[5][i], "invalid": out[6][i],
                "clipping": out[7][i], "predicted": predicted, "constraint": constraint})
    selections = []
    for local, (j, b) in enumerate(pairs):
        choice, info = choose_robust(losses[:, local], feasible[:, local])
        selections.append({"pair_index": offset+local, "profile_index": j, "body_index": b,
            "clinical_profile": profiles[j].source_id, "body_template": bodies[b].name,
            "grid": choice, "axes": GRID[choice] if choice is not None else None, **info})
    return {"selections": selections, "candidate_results": rows, "constraint_rejections": rejected}


def check_stress(rt, engine, patients, profiles, policies, pairs):
    """Large meal and delayed dose, with normal rescue/controller; no refitting."""
    n, steps = len(patients), 2*STEPS
    actual, logged, doses = np.zeros((n, steps)), np.zeros((n, steps)), np.zeros((n, steps))
    amounts = []
    for i, (j, _) in enumerate(pairs):
        grams = float(np.clip(.5*profiles[j].actual_carbs_day, 40, 90))
        amounts.append(grams)
        for k in (72, 72+STEPS):
            actual[i, k] = grams
            logged[i, k] = grams
            doses[i, k+9] = round(grams/policies[j].carb_ratio/.05)*.05  # 45-minute delay
    slow = actual.copy()
    slow[:, 1:] += actual[:, :-1]
    slow[:, 2:] += actual[:, :-2]
    from synthetic.hovorka_hybrid.model import MMOL_PER_GRAM
    slow *= MMOL_PER_GRAM/15
    out, _ = execute(rt, engine, patients, profiles, policies, pairs, (slow, logged, doses, actual, np.zeros_like(actual)))
    valid = (out[5] <= .001) & (out[6] == 0)
    return valid, {"passed": int(valid.sum()), "attempted": n, "valid": valid,
        "repair_fraction": out[5], "invalid_fraction": out[6], "meal_grams": amounts,
        "rule": "Two-day 40-90g meal/45-minute delayed-dose challenge; all states valid and <=0.1% Q1 repair; CGM clipping reported, not a stress veto",
        "sensor_clipped_fraction": out[7]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=Path("data/cache/py-mgipsim"))
    parser.add_argument("--real-cache", type=Path, default=Path("data/cache/hovorka_posterior_real_v1.parquet"))
    parser.add_argument("--output", type=Path, default=Path("data/output/hovorka_hybrid_v3"))
    parser.add_argument("--days", type=int, default=60)
    parser.add_argument("--seed", type=int, default=20261028)
    args = parser.parse_args()
    if not 30 <= args.days <= 60:
        parser.error("Main realism audit must use 30-60 matched days from the frozen cache")
    if (args.output/"result.json").exists():
        parser.error("Completed output exists; choose a new directory")
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    selection = json.loads(args.real_cache.with_suffix(".json").read_text(encoding="utf-8"))
    ids = selection["selected_ids"]
    if len(ids)!=80 or len(set(ids))!=80:
        raise ValueError("Expected frozen 16+64 unique people")
    lookup = {f["id"][0]: f.sort("date") for f in pl.read_parquet(args.real_cache).partition_by("id", maintain_order=True)}
    calibration = [lookup[uid] for uid in ids[:16]]
    profiles, day_fit = fit_profiles(calibration)
    policies, policy_fit = fit_treatment(calibration, profiles)
    rt, bodies = runtime(args.upstream), load_patients(args.upstream)
    engine = make_integrator_v2(rt.model.model)
    pairs = proposed_pairs(args.seed)
    seeds = (args.seed+1701, args.seed+2903)
    digest = hashlib.sha256()
    for file in (Path(__file__), Path(__file__).with_name("calibrated.py"), Path(__file__).with_name("model.py"),
                 Path(__file__).with_name("screen_v2.py"), Path(__file__).with_name("screen.py"), args.real_cache):
        digest.update(file.read_bytes())
    protocol = {"version": 3, "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "upstream_commit": upstream_commit(args.upstream), "code_and_cache_sha256": digest.hexdigest(),
        "grid": [list(x) for x in GRID], "pairs": [list(x) for x in pairs], "calibration_seeds": list(seeds),
        "calibration_ids": ids[:16], "audit_ids": ids[16:], "sensor_sd_mgdl": 5,
        "selection": "Hard validity on both calibration calendars; mean loss +0.25 worst loss +0.05 squared log-axis norm; equal profile quotas before audit"}
    path = args.output/"protocol.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != protocol:
        raise ValueError("Checkpoint protocol differs from current code/data/settings")
    save(path, protocol)
    selections = []
    for offset in range(0, len(pairs), 4):
        path = args.output/f"fit_batch_{offset:03}.json"
        if path.exists():
            batch = json.loads(path.read_text(encoding="utf-8"))
        else:
            batch = fit_batch(rt, engine, bodies, profiles, policies, calibration, day_fit,
                              pairs[offset:offset+4], offset, seeds)
            save(path, batch)
        selections.extend(batch["selections"])
        print(f"Fit {offset+4}/{len(pairs)} joint configurations; feasible {sum(s['grid'] is not None for s in selections)}", flush=True)
    selected, balance = balanced_selection(selections, len(profiles))
    save(args.output/"pool_selection.json", {"selections": selections, "balance": balance})
    if not selected:
        save(args.output/"result.json", {"protocol": protocol, "pool_selection": selections, "balance": balance,
            "decision": "No balanced supported clinical cohort; do not emit bulk data", "elapsed_seconds": time.perf_counter()-started})
        return
    patients, selected_pairs, constraints = [], [], []
    for s in selected:
        j, b = s["profile_index"], s["body_index"]
        anchored, _ = anchor_body(rt.model, bodies[b], profiles[j], f"joint_{s['pair_index']:03}")
        patient, constraint = constrain_response(rt, anchored, GRID[s["grid"]])
        patients.append(patient)
        selected_pairs.append((j, b))
        constraints.append(constraint)
    valid_stress, stress = check_stress(rt, engine, patients, profiles, policies, selected_pairs)
    # Preserve the selected pool even when stress fails: no post-hoc population repair.
    manifest = {"protocol": protocol, "clinical_profiles": [asdict(p) for p in profiles],
        "treatment_profiles": [asdict(p) for p in policies], "day_fit": day_fit, "policy_fit": policy_fit,
        "selected": selected, "balance": balance, "constraints": constraints,
        "equilibrium": equilibrium_check(rt, patients), "stress": stress,
        "warning": "Joint finite-grid fits and 96 proposed configurations are not independent new physiologies"}
    save(args.output/"manifest.json", manifest)
    audit = [lookup[uid].head(args.days*STEPS) for uid in ids[16:]]
    real = pl.concat(audit)
    real.write_parquet(args.output/"real_audit.parquet")
    real_var, real_metrics = variability(real), [summaries(f) for f in audit]
    records, first, accepted = [], None, []
    for c, seed in enumerate((args.seed+4109, args.seed+7919)):
        bank = record_inputs(profiles, policies, selected_pairs, args.days+7, seed, day_fit)
        out, challenge = execute(rt, engine, patients, profiles, policies, selected_pairs, bank)
        frame, numerical = frame_from_result(patients, out, 7, seed)
        frame = frame.with_columns(pl.lit("SIM-Hovorka-Hybrid-v3").alias("source_file"))
        frame.write_parquet(args.output/f"joint_calendar_{c+1}.parquet")
        record = audit_record(real, frame, numerical, real_metrics, real_var, args.seed)
        record["insulin_challenge"] = challenge
        record["meal_challenge"] = meal_check(rt, patients)
        records.append(record)
        accepted.append(numerical_mask(out[5], out[6], out[7]))
        if first is None:
            first = frame
        else:
            record["calendar_separation"] = calendar_separation(day_frame(first), day_frame(frame), args.seed)
        save(args.output/f"calendar_{c+1}.json", record)
        print(json.dumps({"calendar": c+1, "records": len(patients), "gate": record["realism_gate"]["metrics_passed"],
            "numerical": numerical["accepted_people"], "within_sd": record["variability"]["within_sd"],
            "between_sd": record["variability"]["between_sd"], "auc": record["c2st"]["mean_auc"]}), flush=True)
    common = np.logical_and.reduce(accepted) & valid_stress
    result = {"manifest": manifest, "real_variability": real_var, "calendars": records,
        "attempted_audit_rows": sum(r["rows"] for r in records),
        "both_calendars_and_stress_accepted": int(common.sum()),
        "nominal_rows_for_computationally_passing_subset": int(common.sum())*args.days*STEPS*2,
        "capacity_warning": "Nominal computation count only; realism, coverage and forecasting utility must qualify it before it is useful training data",
        "decision": "Research screen; no train-sized useful-data claim", "elapsed_seconds": time.perf_counter()-started,
        "audit_status": "Same 64 development people; not fresh final confirmation"}
    save(args.output/"result.json", result)
    print("Saved", args.output/"result.json", flush=True)


if __name__ == "__main__":
    main()
