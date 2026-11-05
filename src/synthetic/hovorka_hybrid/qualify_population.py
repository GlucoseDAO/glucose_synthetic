"""Prospective third-calendar check of computationally passing V3 configurations.

Selection uses fixed numerical/stress criteria only. No coefficients, policies,
sensor settings or marginal-realism targets are changed after V3's audit.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import polars as pl

from synthetic.hovorka_hybrid.calibrated import TreatmentProfile, constrain_response, make_integrator_v2
from synthetic.hovorka_hybrid.model import ClinicalProfile, STEPS, anchor_body
from synthetic.hovorka_hybrid.population import GRID, execute, numerical_mask, record_inputs
from synthetic.hovorka_hybrid.screen import frame_from_result, variability
from synthetic.hovorka_hybrid.screen_v2 import audit_record, save
from synthetic.py_mgipsim.capacity_probe import load_patients, upstream_commit
from synthetic.py_mgipsim.posterior import runtime, summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("data/output/hovorka_hybrid_v3"))
    args = parser.parse_args()
    folder = args.run/"qualification"
    if (folder/"result.json").exists():
        parser.error("Completed prospective check already exists")
    original = json.loads((args.run/"result.json").read_text(encoding="utf-8"))
    manifest = original["manifest"]
    protocol = manifest["protocol"]
    if protocol["grid"] != [list(x) for x in GRID]:
        raise ValueError("Grid changed since original population fit")
    masks = [numerical_mask(a["numerical"]["repair_fraction_per_person"],
        a["numerical"]["invalid_step_fraction_per_person"], a["numerical"]["sensor_clipped_fraction_per_person"])
        for a in original["calendars"]]
    common = np.logical_and.reduce(masks) & np.array(manifest["stress"]["valid"])
    selected = [s for s, keep in zip(manifest["selected"], common, strict=True) if keep]
    if len(selected)<3:
        raise ValueError("Too few configurations pass the fixed qualification criteria")
    profiles = [ClinicalProfile(**p) for p in manifest["clinical_profiles"]]
    policies = [TreatmentProfile(**p) for p in manifest["treatment_profiles"]]
    upstream = Path(protocol["settings"]["upstream"])
    if upstream_commit(upstream) != protocol["upstream_commit"]:
        raise ValueError("Upstream changed")
    rt, bodies = runtime(upstream), load_patients(upstream)
    patients, pairs = [], []
    for s in selected:
        j, b = s["profile_index"], s["body_index"]
        anchored, _ = anchor_body(rt.model, bodies[b], profiles[j], f"joint_{s['pair_index']:03}")
        patient, _ = constrain_response(rt, anchored, GRID[s["grid"]])
        patients.append(patient)
        pairs.append((j, b))
    counts = Counter(j for j, _ in pairs)
    weights = [{"id": p.name, "profile_index": j, "weight_for_equal_profile_mixture": 1/(len(counts)*counts[j])}
               for p, (j, _) in zip(patients, pairs, strict=True)]
    seed, days = protocol["settings"]["seed"]+12347, protocol["settings"]["days"]
    frozen = {"selected": selected, "seed": seed, "days": days, "profile_counts": dict(counts),
        "mixture_weights": weights, "rule": "Pass both prior calendars and predeclared stress; no marginal-metric selection",
        "scope": "Same 16 clinical sources; rejection may alter support; weights preserve equal-source mixture only for future controlled arms"}
    save(folder/"selection.json", frozen)
    bank = record_inputs(profiles, policies, pairs, days+7, seed, manifest["day_fit"])
    engine = make_integrator_v2(rt.model.model)
    out, challenge = execute(rt, engine, patients, profiles, policies, pairs, bank)
    frame, numerical = frame_from_result(patients, out, 7, seed)
    frame = frame.with_columns(pl.lit("SIM-Hovorka-Hybrid-v3-prospective").alias("source_file"))
    frame.write_parquet(folder/"calendar_3.parquet")
    real = pl.read_parquet(args.run/"real_audit.parquet")
    reference = [summaries(f) for f in real.partition_by("id", maintain_order=True)]
    record = audit_record(real, frame, numerical, reference, variability(real), protocol["settings"]["seed"])
    passed = numerical_mask(out[5], out[6], out[7])
    record.update({"selection": frozen, "insulin_challenge": challenge,
        "third_calendar_accepted": int(passed.sum()), "tested_records": len(patients),
        "nominal_rows_passing_all_three_calendars": int(passed.sum())*days*STEPS*3,
        "decision": "Numerical survival is not realism, independent body count or demonstrated forecasting utility",
        "audit_status": "New event/noise calendar; same reused 64-person development reference"})
    save(folder/"result.json", record)
    print(json.dumps({"records": len(patients), "new_calendar_accepted": int(passed.sum()),
        "gate": record["realism_gate"]["metrics_passed"], "variability": record["variability"],
        "auc": record["c2st"]["mean_auc"], "profile_counts": dict(counts)}), flush=True)


if __name__ == "__main__":
    main()
