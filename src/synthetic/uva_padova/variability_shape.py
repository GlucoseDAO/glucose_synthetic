"""Same-meal glucose RMSE for knob moves that the day summaries barely saw.

Pairs each day with the same day of the unperturbed user (same meal seed), so the
difference is the knob and not a new meal draw. A different meal seed is the reference
for how far two fortnights of one user already sit.
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from synthetic.generators.uva_padova import Tuning, _preload_tables, _tables
from synthetic.uva_padova.variability_bounds import _job, _run_job, midpoint_person


def paired(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    a = a[1:]
    b = b[1:]
    err = a - b
    rmse = np.sqrt(np.mean(err * err, axis=1))
    az = a - a.mean(axis=1, keepdims=True)
    bz = b - b.mean(axis=1, keepdims=True)
    corr = (az * bz).sum(axis=1) / (np.sqrt((az * az).sum(axis=1) * (bz * bz).sum(axis=1)) + 1e-9)
    return {
        "median_rmse_mgdl": float(np.median(rmse)),
        "median_corr": float(np.median(corr)),
        "days": int(len(rmse)),
    }


def main() -> None:
    root = Path(__file__).resolve().parents[3]
    tuning = Tuning.from_json(root / "docs" / "synthetic" / "generator_config_v4.json")
    who = midpoint_person(_tables()[2]["adult"][0], tuning, loop=True)
    adult = who.base_name
    td = tuning.to_json()
    days = 8
    jobs = [
        _job(td, id_="base", name=adult, loop=True, days=days, seed=11, glucose=True),
        _job(td, id_="other_meals", name=adult, loop=True, days=days, seed=29, glucose=True),
    ]
    for key, factor in (
        ("Vmx", 1.10), ("Vmx", 1.20), ("Vmx", 1.40),
        ("kabs", 1.20), ("kabs", 1.40),
        ("kmax", 1.20), ("kmax", 1.40),
        ("ki", 1.50), ("ksc", 1.50), ("p2u", 1.50),
    ):
        jobs.append(_job(
            td, id_=f"{key}:x{factor:.2f}", name=adult, loop=True, days=days, seed=11,
            glucose=True, scales={key: factor},
        ))
    jobs.append(_job(
        td, id_="basal:+0.10", name=adult, loop=True, days=days, seed=11, glucose=True,
        overrides={"basal_factor": who.basal_factor + 0.10},
    ))
    jobs.append(_job(
        td, id_="target:+10", name=adult, loop=True, days=days, seed=11, glucose=True,
        overrides={"target": who.target + 10.0},
    ))
    jobs.append(_job(
        td, id_="delay:+40", name=adult, loop=True, days=days, seed=11, glucose=True,
        overrides={"bolus_delay": who.bolus_delay + 40.0},
    ))
    found: dict[str, np.ndarray] = {}
    with ProcessPoolExecutor(max_workers=7, initializer=_preload_tables) as pool:
        pending = [pool.submit(_run_job, spec) for spec in jobs]
        for fut in as_completed(pending):
            payload = fut.result()
            found[payload["id"]] = payload["glucose"]
    base = found["base"]
    report = {key: paired(base, gluc) for key, gluc in found.items() if key != "base"}
    out = root / "docs" / "synthetic" / "VARIABILITY.json"
    doc = json.loads(out.read_text(encoding="utf-8"))
    doc["shape_same_meals"] = {
        "days": days,
        "note": "median RMSE and correlation of clock-aligned days against the unperturbed stay, same meal seed, except other_meals",
        "pairs": report,
    }
    out.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    for key, row in sorted(report.items()):
        print(f"{key}: rmse={row['median_rmse_mgdl']:.1f}  r={row['median_corr']:.3f}", flush=True)


if __name__ == "__main__":
    main()
