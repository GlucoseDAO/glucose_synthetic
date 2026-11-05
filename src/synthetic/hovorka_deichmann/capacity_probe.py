"""Bounded capacity screen for the experimental Hovorka-Deichmann simulator."""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import polars as pl

from synthetic.py_mgipsim.free_living_probe import duplicate_screen
from synthetic.uva_padova.long_stay_probe import (
    _energy,
    _floor,
    day_frame,
    gate_against_v4,
    saturation,
    spread,
)

MMOLL_TO_MGDL = 18.0182
MINUTES_PER_DAY = 1_440
SAMPLE_MINUTES = 5
STEPS_PER_DAY = MINUTES_PER_DAY // SAMPLE_MINUTES
TARGET_ROWS = 132_772_529
DEFAULT_PATIENTS = 6
DEFAULT_DAYS = 14
COHORT_SEEDS = (7, 29)
PARAMETER_DRAWS = 500


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--patients", type=int, default=DEFAULT_PATIENTS)
    parser.add_argument("--days", type=int, default=DEFAULT_DAYS)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def upstream_commit(upstream: Path) -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=upstream,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def add_upstream_to_path(upstream: Path) -> None:
    resolved = str(upstream.resolve())
    if resolved not in sys.path:
        sys.path.insert(0, resolved)


def parameter_geometry(draws: list[Mapping[str, float]]) -> dict[str, Any]:
    names = sorted(
        {
            key
            for draw in draws
            for key, value in draw.items()
            if isinstance(value, (int, float)) and np.isfinite(float(value))
        }
    )
    matrix = np.asarray(
        [[float(draw[name]) for name in names] for draw in draws],
        dtype=float,
    )
    varying = np.ptp(matrix, axis=0) > 1e-12
    selected = matrix[:, varying]
    z = (selected - selected.mean(axis=0)) / selected.std(axis=0)
    singular = np.linalg.svd(z, full_matrices=False, compute_uv=False)
    eigenvalues = singular**2 / max(len(z) - 1, 1)
    shares = eigenvalues / eigenvalues.sum()
    cumulative = np.cumsum(shares)
    distances = np.linalg.norm(z[:, None, :] - z[None, :, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    nearest = distances.min(axis=1)
    return {
        "draws": len(draws),
        "numeric_parameters": len(names),
        "varying_parameters": int(varying.sum()),
        "varying_parameter_names": [
            name for name, flag in zip(names, varying, strict=True) if flag
        ],
        "matrix_rank": int(np.linalg.matrix_rank(z)),
        "participation_ratio": float(1.0 / np.square(shares).sum()),
        "components_for_90_percent_variance": int(
            np.searchsorted(cumulative, 0.90) + 1
        ),
        "components_for_95_percent_variance": int(
            np.searchsorted(cumulative, 0.95) + 1
        ),
        "nearest_neighbor_distance": {
            "p10": float(np.percentile(nearest, 10)),
            "median": float(np.median(nearest)),
            "p90": float(np.percentile(nearest, 90)),
        },
        "warning": (
            "These are nominal prior draws. No real-data posterior or output-space "
            "equivalence test qualifies them as distinct patients."
        ),
    }


def _five_minute_sum(values: np.ndarray) -> np.ndarray:
    return values[: len(values) // SAMPLE_MINUTES * SAMPLE_MINUTES].reshape(
        -1,
        SAMPLE_MINUTES,
    ).sum(axis=1)


def results_to_frame(
    results: Mapping[int, Mapping[str, Any]],
    days: int,
    seed: int,
) -> pl.DataFrame:
    rows: list[pl.DataFrame] = []
    for patient_id, patient_result in results.items():
        day_records = patient_result["days"]
        minute_glucose: list[np.ndarray] = []
        minute_insulin: list[np.ndarray] = []
        minute_carbs: list[np.ndarray] = []
        for day_index in sorted(day_records):
            record = day_records[day_index]
            minute_glucose.append(
                np.asarray(record["blood_glucose"], dtype=float)[:MINUTES_PER_DAY]
            )
            minute_insulin.append(
                np.asarray(record["insulin_mU_min"], dtype=float)[:MINUTES_PER_DAY]
            )
            minute_carbs.append(
                np.asarray(record["cho_mg_min"], dtype=float)[:MINUTES_PER_DAY]
            )
        glucose = np.concatenate(minute_glucose)
        insulin = np.concatenate(minute_insulin)
        carbs = np.concatenate(minute_carbs)
        basal_rate = float(np.median(insulin))
        basal_units = np.full(
            len(glucose) // SAMPLE_MINUTES,
            basal_rate * SAMPLE_MINUTES / 1000.0,
        )
        bolus_units = _five_minute_sum(np.maximum(insulin - basal_rate, 0.0)) / 1000.0
        carb_grams = _five_minute_sum(carbs) / 1000.0
        cgm = glucose[::SAMPLE_MINUTES] * MMOLL_TO_MGDL
        steps = min(len(cgm), days * STEPS_PER_DAY)
        dates = (
            np.datetime64("2021-01-01T00:00")
            + np.arange(steps) * np.timedelta64(SAMPLE_MINUTES, "m")
        ).astype("datetime64[us]")
        rows.append(
            pl.DataFrame(
                {
                    "id": [f"hd_{seed}_{patient_id:03d}"] * steps,
                    "date": dates,
                    "CGM": cgm[:steps],
                    "basal": basal_units[:steps],
                    "bolus": bolus_units[:steps],
                    "carbs": carb_grams[:steps],
                }
            )
        )
    return pl.concat(rows)


def cohort_distance(first_days: pl.DataFrame, second_days: pl.DataFrame) -> dict[str, Any]:
    columns = ["mean_g", "tbr70", "tar250"]
    a = first_days.select(columns).to_numpy().astype(float)
    b = second_days.select(columns).to_numpy().astype(float)
    matched = min(len(a), len(b))
    floor = _floor(a, holdout=min(20, max(5, len(a) // 4)))
    ratio = _energy(a[:matched], b[:matched]) / floor if floor > 0 else float("nan")
    return {
        "first_days": len(a),
        "second_days": len(b),
        "ratio_to_first_cohort_sampling_floor": float(ratio),
        "interpretation": (
            "This compares independently sampled patients and calendars. It is a "
            "replication-distance check, not a same-body second-calendar test."
        ),
    }


def capacity_prediction(
    people: int,
    days: int,
    elapsed_seconds: float,
    generated_rows: int,
    saturation_result: dict[str, Any],
) -> dict[str, Any]:
    tested_prefix = max(
        (int(row["days"]) for row in saturation_result.get("curve", [])),
        default=0,
    )
    credited_days = saturation_result.get("useful_days")
    required_users_at_30_days = math.ceil(TARGET_ROWS / (30 * STEPS_PER_DAY))
    projected_runtime_days = (
        elapsed_seconds / generated_rows * TARGET_ROWS / 86_400.0
        if generated_rows
        else float("nan")
    )
    return {
        "target_rows": TARGET_ROWS,
        "tested_people_per_cohort": people,
        "tested_days_per_person": days,
        "longitudinal_saturation_resolved": credited_days is not None,
        "largest_tested_prefix_days": tested_prefix,
        "users_required_if_30_days_are_useful": required_users_at_30_days,
        "mechanical_runtime_projection_days_single_process": projected_runtime_days,
        "qualified_distinct_users": None,
        "quality_adjusted_train_size_supported": False,
        "prediction": (
            "Arbitrary Monte Carlo draws make the raw row count mechanically possible, "
            "but no calibrated posterior, output-equivalence count, long-stay horizon, "
            "or held-out utility result supports a train.parquet-sized quality claim."
        ),
    }


def main() -> None:
    args = parse_args()
    began = time.perf_counter()
    upstream = args.upstream.resolve()
    add_upstream_to_path(upstream)

    try:
        from src.export import ExportConfig
        from src.parameters import generate_monte_carlo_patients
        from src.simulation import run_simulation
        from src.simulation_config import SimulationConfig
    except ImportError as exc:
        raise RuntimeError(f"Could not import upstream checkout {upstream}") from exc

    prior_draws = generate_monte_carlo_patients(
        PARAMETER_DRAWS,
        standard_patient=False,
        seed=101,
    )
    frames: list[pl.DataFrame] = []
    diagnostics: list[dict[str, float | int]] = []
    cohort_seconds: list[float] = []
    for seed in COHORT_SEEDS:
        cohort_start = time.perf_counter()
        config = SimulationConfig(
            n_patients=args.patients,
            n_days=args.days,
            international_unit=True,
            random_scenarios=True,
            random_seed=seed,
            enable_plots=False,
        )
        payload = run_simulation(
            config,
            ExportConfig(export_to_parquet=False, export_to_csv=False),
            return_results=True,
            return_diagnostics=True,
            show_progress=False,
            show_summary=False,
        )
        if not isinstance(payload, tuple):
            raise RuntimeError("Upstream simulation did not return diagnostics")
        results, diagnostic = payload
        frames.append(results_to_frame(results, args.days, seed))
        diagnostics.append(diagnostic)
        cohort_seconds.append(time.perf_counter() - cohort_start)

    first_days = day_frame(frames[0])
    second_days = day_frame(frames[1])
    gate = gate_against_v4(frames[0])
    variability = spread(first_days)
    saturation_result = saturation(
        first_days,
        holdout=4,
        lengths=(3, 7, 10),
    )
    elapsed = time.perf_counter() - began
    generated_rows = sum(frame.height for frame in frames)
    report = {
        "model": "experimental Hovorka-Deichmann patient generator",
        "upstream_repository": (
            "https://github.com/federicomarra/dtu-mt-patient-generator"
        ),
        "upstream_commit": upstream_commit(upstream),
        "license": (
            "MIT text in README; evaluated checkout has no separate LICENSE file"
        ),
        "validation_status": (
            "Upstream explicitly states that it has not been validated against real T1D data"
        ),
        "experiment": {
            "accepted_patients_per_cohort": args.patients,
            "days_per_patient": args.days,
            "cohort_seeds": list(COHORT_SEEDS),
            "generated_five_minute_rows": generated_rows,
            "seconds": round(elapsed, 1),
            "seconds_per_cohort": [round(value, 1) for value in cohort_seconds],
            "upstream_defaults_preserved": True,
        },
        "prior_geometry": parameter_geometry(prior_draws),
        "acceptance": diagnostics,
        "realism_gate_first_cohort": gate,
        "variability_first_cohort": variability,
        "short_horizon_saturation": saturation_result,
        "independent_cohort_distance": cohort_distance(first_days, second_days),
        "duplicates_first_cohort": duplicate_screen(frames[0]),
        "capacity_prediction": capacity_prediction(
            args.patients,
            args.days,
            elapsed,
            generated_rows,
            saturation_result,
        ),
        "extension_potential": {
            "engineering_strengths": [
                "Arbitrary Monte Carlo patient generation with explicit rejection",
                "Hovorka core plus published aerobic-exercise state structure",
                "Behavior overlays, sensor process, dawn effect, safety policy, and labels",
                "Patient parameters and acceptance pipeline are directly editable in Python",
            ],
            "required_scientific_updates": [
                "Replace independent literature-prior sampling with a joint posterior fitted on calibration-only real people",
                "Validate adult exercise responses; anaerobic and multi-day exercise caps are currently experimental",
                "Add correlated day-to-day insulin-sensitivity and action-time states fitted from longitudinal data",
                "Calibrate behavior, therapy, sensor, and missingness layers on separate real data",
                "Count output-space equivalence classes and same-body calendar separation before scaling",
                "Pass held-out distribution, coverage, and forecast-utility gates",
            ],
            "could_be_updated_to_fit_requirement": (
                "Plausible as a research architecture, unproven as a corpus engine. "
                "The required work is population fitting and external validation, "
                "not parameter-range tuning."
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    failed = [
        row["metric"] for row in gate["metrics"] if not row["inside"]
    ]
    print(
        json.dumps(
            {
                "experiment": report["experiment"],
                "prior_geometry": report["prior_geometry"],
                "acceptance": diagnostics,
                "realism_passed": gate["passed"],
                "failed_metrics": failed,
                "variability": variability,
                "saturation": saturation_result,
                "cohort_distance": report["independent_cohort_distance"],
                "capacity_prediction": report["capacity_prediction"],
            },
            indent=2,
        )
    )
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
