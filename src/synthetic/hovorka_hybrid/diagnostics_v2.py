"""Fixed same-context template-transfer diagnostic; no fitting or retuning."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from synthetic.hovorka_hybrid.calibrated import (
    TreatmentProfile, calendar_v2, constrain_response, make_integrator_v2, policy_array,
)
from synthetic.hovorka_hybrid.model import (
    ClinicalProfile, STEPS, anchor_body, initial_states, insulin_response, sensor_error,
)
from synthetic.hovorka_hybrid.screen import frame_from_result, variability
from synthetic.hovorka_hybrid.screen_v2 import save
from synthetic.py_mgipsim.capacity_probe import load_patients, upstream_commit
from synthetic.py_mgipsim.posterior import runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("data/output/hovorka_hybrid_v2"))
    args = parser.parse_args()
    result = json.loads((args.run/"result.json").read_text(encoding="utf-8"))
    manifest = result["manifest"]
    settings = manifest["settings"]
    if settings["patients"] != 32:
        raise ValueError("This diagnostic requires the frozen 16+16 template assignments")
    rt = runtime(Path(settings["upstream"]))
    if upstream_commit(Path(settings["upstream"])) != manifest["upstream_commit"]:
        raise ValueError("Upstream changed since the frozen experiment")
    bodies = {p.name: p for p in load_patients(Path(settings["upstream"]))}
    profiles = [ClinicalProfile(**p) for p in manifest["clinical_profiles"]]
    policies = [TreatmentProfile(**p) for p in manifest["treatment_profiles"]]
    patients = []
    for i, (meta, axes) in enumerate(zip(manifest["anchor_metadata"], manifest["selected_constraints"], strict=True)):
        anchored, _ = anchor_body(rt.model, bodies[meta["body_template"]], profiles[i % 16], f"v2_{i:03}")
        p, _ = constrain_response(rt, anchored, (axes["peripheral_scale"], axes["insulin_time_scale"], axes["meal_time_scale"]))
        patients.append(p)
    days, burn, seed = settings["days"], 7, settings["seed"]+7
    single = calendar_v2(profiles, policies, days+burn, seed, manifest["day_fit"])
    slow, logged, doses, actual = [np.tile(a, (2, 1)) for a in single]
    # Match the first 16 original noise streams exactly; duplicate to the other templates.
    noise = sensor_error(32, slow.shape[1], seed+10000)
    noise[16:] = noise[:16]
    effect, _ = insulin_response(rt, patients)
    engine = make_integrator_v2(rt.model.model)
    output = engine(initial_states(rt, patients), np.stack([p.parameters for p in patients]),
        slow, logged, doses, actual, noise, np.array([p.basal_units_per_hour for p in patients]),
        effect, np.array([p.target_mgdl for p in profiles]*2), policy_array(policies*2))
    frame, numerical = frame_from_result(patients, output, burn, seed)
    original = pl.read_parquet(args.run/"calibrated_core_calendar_1.parquet")
    first_ids = [f"v2_{i:03}" for i in range(16)]
    first = frame.filter(pl.col("id").is_in(first_ids)).sort("id", "date")
    previous = original.filter(pl.col("id").is_in(first_ids)).sort("id", "date")
    error = float(np.max(np.abs(first["CGM"].to_numpy()-previous["CGM"].to_numpy())))
    if error > 1e-9:
        raise AssertionError(f"Diagnostic failed to reconstruct frozen fitted-template outputs: {error}")
    means = [float(frame.filter(pl.col("id")==f"v2_{i:03}")["CGM"].mean()) for i in range(32)]
    gaps = np.abs(np.array(means[:16])-np.array(means[16:]))
    second = frame.filter(~pl.col("id").is_in(first_ids))
    diagnostic = {"protocol": "Duplicate actual meals, logged meals, planned meal doses, sensor errors and clinical settings for each template pair; no refit",
        "fitted_template_reconstruction_max_error_mgdl": error,
        "fitted_template_variability": variability(first), "different_template_variability": variability(second),
        "absolute_pair_mean_glucose_gap_mgdl": {"median": float(np.median(gaps)),
            "p10": float(np.percentile(gaps, 10)), "p90": float(np.percentile(gaps, 90)), "per_profile": gaps},
        "numerical": numerical, "seed": seed, "days": days,
        "interpretation": "Transfer changes the body and body-derived response/IOB settings together. It does not isolate a single physiological coefficient.",
        "qualification": "Diagnostic only; no new population or useful-row count"}
    save(args.run/"template_transfer.json", diagnostic)
    print(json.dumps({"reconstruction_error": error, "median_pair_mean_gap": float(np.median(gaps)),
        "first_between_sd": diagnostic["fitted_template_variability"]["between_sd"],
        "second_between_sd": diagnostic["different_template_variability"]["between_sd"]}), flush=True)


if __name__ == "__main__":
    main()
