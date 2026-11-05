"""Fixed drift-off ablation of a completed posterior pilot; never refits it."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from synthetic.py_mgipsim.posterior import (
    clean_json, draw_population, free_calendar, runtime, summaries, two_sample,
)
from synthetic.py_mgipsim.capacity_probe import load_patients
from synthetic.realism import compare
from synthetic.uva_padova.long_stay_probe import day_frame, spread


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads((args.run/"result.json").read_text(encoding="utf-8"))
    settings = result["settings"]
    posterior = json.loads((args.run/"posterior.json").read_text(encoding="utf-8"))["particles"]
    cached = pl.read_parquet(settings["selection_cache"])
    lookup = {p["id"][0]:p for p in cached.partition_by("id",maintain_order=True)}
    calibration = [lookup[uid] for uid in result["calibration_ids"]]
    real = pl.concat([lookup[uid] for uid in result["audit_ids"]])
    upstream = Path(settings["upstream"])
    rt = runtime(upstream)
    bodies = load_patients(upstream)
    patients, policies, picks = draw_population(posterior,bodies,calibration,settings["patients"],settings["seed"]+1)
    assert len(np.unique(picks)) == result["posterior_unique_selected_particles"]
    # Same bodies, policy draws, events, doses, seed and sensor; only drift changes.
    frame, numerical = free_calendar(rt,patients,policies,settings["days"],settings["seed"]+7,drift=False)
    frame.write_parquet(args.run/"drift_off.parquet")
    rows, passed = compare([summaries(lookup[uid]) for uid in result["audit_ids"]],
                           [summaries(p) for p in frame.partition_by("id",maintain_order=True)])
    ablation = {"comparison":"Same first calendar; daily SI/action-time deviations set to zero, no refit",
                "numerical":numerical,"realism_gate":{"passed":passed,"rows":rows},
                "variability":spread(day_frame(frame)),"c2st":two_sample(real,frame,settings["seed"])}
    (args.run/"drift_off.json").write_text(json.dumps(clean_json(ablation),indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(clean_json({"numerical":{k:v for k,v in numerical.items() if not k.endswith("per_person")},"variability":ablation["variability"],
                               "gate_metrics_passed":sum(r["key"] and r["inside"] for r in rows),
                               "c2st":ablation["c2st"]}),indent=2))


if __name__ == "__main__":
    main()
