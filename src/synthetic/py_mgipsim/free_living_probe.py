"""Bounded free-living realism and variability screen for py-mgipsim.

The experiment uses all 20 bundled extended-Hovorka patients for two
independent 45-day calendars. It deliberately stops below one million generated
five-minute rows so the first falsification run remains cheap.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from synthetic.py_mgipsim.capacity_probe import (
    GRAMS_PER_MOLE_GLUCOSE,
    Patient,
    add_upstream_to_path,
    load_patients,
    simulate,
    upstream_commit,
)
from synthetic.realism import KEY_METRICS
from synthetic.uva_padova.long_stay_probe import (
    _energy,
    _floor,
    day_frame,
    gate_against_v4,
    saturation,
    spread,
)

MINUTES_PER_DAY = 1_440
STEPS_PER_DAY = 288
SAMPLE_MINUTES = 5
DEFAULT_DAYS = 45
CALENDAR_SEEDS = (7, 29)
MEAL_DURATION_MINUTES = 15
TARGET_ROWS = 132_772_529


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--days", type=int, default=DEFAULT_DAYS)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def build_free_living_inputs(
    patients: list[Patient],
    days: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create past-observable meals, meal boluses, basal, and exercise."""
    rng = np.random.default_rng(seed)
    n_people = len(patients)
    minutes = days * MINUTES_PER_DAY
    inputs = np.zeros((n_people, 5, minutes), dtype=float)
    logged_carbs = np.zeros((n_people, minutes), dtype=float)
    delivered_bolus = np.zeros((n_people, minutes), dtype=float)
    basal = np.asarray([patient.basal_units_per_hour for patient in patients])
    inputs[:, 3, :] = basal[:, None] * 1000.0 / 60.0
    resting_hr = np.asarray([patient.parameters[15] for patient in patients])
    maximum_hr = np.asarray([patient.parameters[16] for patient in patients])
    inputs[:, 2, :] = resting_hr[:, None]

    meal_specs = ((7.5, 45.0), (12.5, 65.0), (18.5, 75.0))
    for person_index, patient in enumerate(patients):
        for day in range(days):
            day_start = day * MINUTES_PER_DAY
            for nominal_hour, nominal_grams in meal_specs:
                meal_minute = int(
                    np.clip(
                        day_start
                        + nominal_hour * 60.0
                        + rng.normal(0.0, 40.0),
                        day_start + 30,
                        day_start + MINUTES_PER_DAY - 90,
                    )
                )
                grams = float(
                    np.clip(
                        nominal_grams * rng.lognormal(mean=-0.5 * 0.20**2, sigma=0.20),
                        15.0,
                        130.0,
                    )
                )
                _add_meal(
                    inputs,
                    logged_carbs,
                    delivered_bolus,
                    person_index,
                    patient,
                    meal_minute,
                    grams,
                    rng,
                )
            if rng.random() < 0.35:
                snack_minute = int(
                    day_start + 15.5 * 60.0 + rng.normal(0.0, 55.0)
                )
                snack_minute = int(
                    np.clip(
                        snack_minute,
                        day_start + 30,
                        day_start + MINUTES_PER_DAY - 90,
                    )
                )
                _add_meal(
                    inputs,
                    logged_carbs,
                    delivered_bolus,
                    person_index,
                    patient,
                    snack_minute,
                    float(rng.uniform(10.0, 30.0)),
                    rng,
                )
            if rng.random() < 3.0 / 7.0:
                start = int(
                    np.clip(
                        day_start + rng.choice((7.0, 17.5)) * 60.0 + rng.normal(0.0, 45.0),
                        day_start + 30,
                        day_start + MINUTES_PER_DAY - 90,
                    )
                )
                duration = int(rng.integers(30, 61))
                reserve = float(rng.uniform(0.40, 0.60))
                heart_rate = resting_hr[person_index] + reserve * (
                    maximum_hr[person_index] - resting_hr[person_index]
                )
                inputs[person_index, 2, start : start + duration] = heart_rate
    return inputs, logged_carbs, delivered_bolus


def _add_meal(
    inputs: np.ndarray,
    logged_carbs: np.ndarray,
    delivered_bolus: np.ndarray,
    person_index: int,
    patient: Patient,
    minute: int,
    grams: float,
    rng: np.random.Generator,
) -> None:
    meal_mmol = grams * 1000.0 / GRAMS_PER_MOLE_GLUCOSE
    inputs[
        person_index,
        1,
        minute : minute + MEAL_DURATION_MINUTES,
    ] += meal_mmol / MEAL_DURATION_MINUTES
    logged_carbs[person_index, minute] += grams
    if rng.random() >= 0.10:
        counted = grams * float(rng.lognormal(mean=-0.5 * 0.15**2, sigma=0.15))
        units = counted / patient.carb_insulin_ratio
        bolus_minute = int(
            np.clip(
                minute + rng.normal(5.0, 15.0),
                0,
                inputs.shape[2] - 1,
            )
        )
        inputs[person_index, 3, bolus_minute] += units * 1000.0
        delivered_bolus[person_index, bolus_minute] += units


def add_sensor_process(clean_glucose: np.ndarray, seed: int) -> np.ndarray:
    """Add a small correlated observation error without changing physiology."""
    rng = np.random.default_rng(seed + 10_000)
    observed = clean_glucose[:, ::SAMPLE_MINUTES].copy()
    phi = 0.70
    stationary_sd = 7.0
    innovation_sd = stationary_sd * math.sqrt(1.0 - phi**2)
    error = np.zeros_like(observed)
    error[:, 0] = rng.normal(0.0, stationary_sd, size=len(observed))
    for step in range(1, observed.shape[1]):
        error[:, step] = (
            phi * error[:, step - 1]
            + rng.normal(0.0, innovation_sd, size=len(observed))
        )
    observed += error + rng.normal(0.0, 2.0, size=observed.shape)
    return np.clip(observed, 40.0, 400.0)


def to_frame(
    patients: list[Patient],
    glucose: np.ndarray,
    logged_carbs: np.ndarray,
    delivered_bolus: np.ndarray,
    days: int,
    seed: int,
) -> pl.DataFrame:
    steps = days * STEPS_PER_DAY
    timestamps = (
        np.datetime64("2020-01-01T00:00")
        + np.arange(steps) * np.timedelta64(SAMPLE_MINUTES, "m")
    ).astype("datetime64[us]")
    ids: list[str] = []
    dates: list[np.ndarray] = []
    cgm: list[np.ndarray] = []
    basal: list[np.ndarray] = []
    bolus: list[np.ndarray] = []
    carbs: list[np.ndarray] = []
    for index, patient in enumerate(patients):
        ids.extend([f"{patient.name}_calendar_{seed}"] * steps)
        dates.append(timestamps)
        cgm.append(glucose[index])
        basal.append(
            np.full(
                steps,
                patient.basal_units_per_hour / 12.0,
                dtype=float,
            )
        )
        bolus.append(
            delivered_bolus[index].reshape(steps, SAMPLE_MINUTES).sum(axis=1)
        )
        carbs.append(logged_carbs[index].reshape(steps, SAMPLE_MINUTES).sum(axis=1))
    return pl.DataFrame(
        {
            "id": ids,
            "date": np.concatenate(dates),
            "CGM": np.concatenate(cgm),
            "basal": np.concatenate(basal),
            "bolus": np.concatenate(bolus),
            "carbs": np.concatenate(carbs),
        }
    )


def simulate_calendar(
    patients: list[Patient],
    days: int,
    seed: int,
    model_class: type[Any],
    parameters_class: type[Any],
    inputs_class: type[Any],
    signal_class: type[Any],
) -> pl.DataFrame:
    inputs, carbs, bolus = build_free_living_inputs(patients, days, seed)
    clean = simulate(
        patients,
        inputs,
        model_class,
        parameters_class,
        inputs_class,
        signal_class,
    )
    observed = add_sensor_process(clean, seed)
    return to_frame(patients, observed, carbs, bolus, days, seed)


def calendar_separation(
    first_days: pl.DataFrame,
    second_days: pl.DataFrame,
    seed: int = 0,
    sample_days: int = 10,
) -> dict[str, Any]:
    """Compare equally sized independent calendar samples and within-person floor."""
    rng = np.random.default_rng(seed)
    def body_id(raw: Any) -> str:
        # This probe's exported names append the calendar seed to the body name.
        return re.sub(r"_calendar_\d+$", "", str(raw))

    second_parts = {}
    for part in second_days.partition_by("id", maintain_order=True):
        key = body_id(part["id"][0])
        if key in second_parts:
            raise ValueError(f"multiple second calendars for body {key}")
        second_parts[key] = part
    ratios: list[float] = []
    for first in first_days.partition_by("id", maintain_order=True):
        second = second_parts.get(body_id(first["id"][0]))
        if second is None:
            continue
        columns = ["mean_g", "tbr70", "tar250"]
        a = first.select(columns).to_numpy().astype(float)
        b = second.select(columns).to_numpy().astype(float)
        if min(len(a), len(b)) < 2 * sample_days:
            continue
        floor = _floor(a, holdout=sample_days)
        if np.isfinite(floor) and floor > 0.0:
            draws = [
                _energy(a[rng.choice(len(a), sample_days, replace=False)],
                        b[rng.choice(len(b), sample_days, replace=False)]) / floor
                for _ in range(6)
            ]
            ratios.append(float(np.median(draws)))
    return {
        "n_people": len(ratios),
        "sample_days_each": sample_days,
        "seed": seed,
        "median_ratio_to_within_calendar_floor": float(np.median(ratios)) if ratios else None,
        "p10_ratio": float(np.percentile(ratios, 10)) if ratios else None,
        "p90_ratio": float(np.percentile(ratios, 90)) if ratios else None,
        "calendars_clear_1_25": int(np.sum(np.asarray(ratios) >= 1.25)),
        "individual_ratios": ratios,
        "rule": "exploratory matched-size ratio >= 1.25; confidence-bound qualification remains required",
    }


def duplicate_screen(frame: pl.DataFrame) -> dict[str, Any]:
    closest: list[float] = []
    under_five = 0
    pairs = 0
    for part in frame.sort(["id", "date"]).partition_by("id", maintain_order=True):
        days = part["CGM"].to_numpy().reshape(-1, STEPS_PER_DAY)
        for left in range(len(days)):
            diff = days[left + 1 :] - days[left]
            if not len(diff):
                continue
            rmse = np.sqrt(np.mean(diff**2, axis=1))
            closest.append(float(np.min(rmse)))
            under_five += int(np.sum(rmse < 5.0))
            pairs += len(rmse)
    if not closest:
        return {
            "closest_daily_rmse_mgdl": float("nan"),
            "median_person_closest_daily_rmse_mgdl": float("nan"),
            "pairs_under_5_mgdl_rmse": 0,
            "pairs": 0,
        }
    return {
        "closest_daily_rmse_mgdl": float(np.min(closest)),
        "median_person_closest_daily_rmse_mgdl": float(np.median(closest)),
        "pairs_under_5_mgdl_rmse": under_five,
        "pairs": pairs,
    }


def capacity_prediction(
    saturation_result: dict[str, Any],
    separation: dict[str, Any],
    n_patients: int,
) -> dict[str, Any]:
    tested_prefix = max(
        (int(row["days"]) for row in saturation_result.get("curve", [])),
        default=0,
    )
    credited_days = saturation_result.get("useful_days") or tested_prefix
    credited_days = int(credited_days)
    required_users = (
        math.ceil(TARGET_ROWS / (credited_days * STEPS_PER_DAY))
        if credited_days
        else None
    )
    one_calendar_rows = n_patients * credited_days * STEPS_PER_DAY
    separated = int(separation["calendars_clear_1_25"])
    optimistic_two_calendar_rows = (n_patients + separated) * credited_days * STEPS_PER_DAY
    return {
        "target_rows": TARGET_ROWS,
        "illustrative_days_per_cell": credited_days,
        "days_basis": (
            "first checkpoint at or after 30 days with median ratio at or below 1.25"
            if saturation_result.get("useful_days")
            else "lower bound only; saturation was not reached in the tested prefixes"
        ),
        "users_required_at_illustrative_days": required_users,
        "bundled_patients": n_patients,
        "one_calendar_nominal_rows": one_calendar_rows,
        "one_calendar_nominal_percent_of_target": one_calendar_rows / TARGET_ROWS * 100.0,
        "exploratory_two_calendar_nominal_rows": optimistic_two_calendar_rows,
        "exploratory_two_calendar_nominal_percent_of_target": (
            optimistic_two_calendar_rows / TARGET_ROWS * 100.0
        ),
        "qualified_distinct_users": None,
        "warning": "Arithmetic illustrations only; realism, calendar confidence bounds, and observable population qualification must be established separately.",
        "raw_size_mechanically_possible": True,
        "quality_adjusted_train_size_supported": False,
        "prediction": (
            "The model can mechanically write the target row count by repeating "
            "patients and calendars, but this experiment cannot support treating "
            "those rows as realistic, non-repetitive training information."
        ),
    }


def main() -> None:
    args = parse_args()
    began = time.perf_counter()
    upstream = args.upstream.resolve()
    patients = load_patients(upstream)
    add_upstream_to_path(upstream)
    try:
        from pymgipsim.InputGeneration.signal import Signal
        from pymgipsim.VirtualPatient.Models.T1DM.ExtHovorka.Inputs import Inputs
        from pymgipsim.VirtualPatient.Models.T1DM.ExtHovorka.Model import Model
        from pymgipsim.VirtualPatient.Models.T1DM.ExtHovorka.Parameters import Parameters
    except ImportError as exc:
        raise RuntimeError("Run with `uv run --with numba ...`.") from exc

    frames = [
        simulate_calendar(
            patients,
            args.days,
            seed,
            Model,
            Parameters,
            Inputs,
            Signal,
        )
        for seed in CALENDAR_SEEDS
    ]
    first_days = day_frame(frames[0])
    second_days = day_frame(frames[1])
    gate = gate_against_v4(frames[0])
    variability = spread(first_days)
    saturation_result = saturation(
        first_days,
        holdout=10,
        lengths=(7, 14, 21, 30),
    )
    separation = calendar_separation(first_days, second_days)
    capacity = capacity_prediction(saturation_result, separation, len(patients))
    report = {
        "model": "py-mgipsim T1DM.ExtHovorka",
        "upstream_commit": upstream_commit(upstream),
        "upstream_license": "GPL-3.0",
        "experiment": {
            "patients": len(patients),
            "days_per_calendar": args.days,
            "calendars": len(CALENDAR_SEEDS),
            "calendar_seeds": list(CALENDAR_SEEDS),
            "generated_five_minute_rows": sum(frame.height for frame in frames),
            "policy": (
                "open-loop basal plus three jittered meals/day, optional snack, "
                "10% missed meal boluses, carb-count error, bolus timing error, "
                "and moderate exercise on 3/7 days"
            ),
            "sensor": "AR(1) 7 mg/dL SD plus 2 mg/dL white error, clipped 40-400",
            "seconds": round(time.perf_counter() - began, 1),
        },
        "realism_gate": gate,
        "variability": variability,
        "saturation": saturation_result,
        "second_calendar": separation,
        "duplicates": duplicate_screen(frames[0]),
        "capacity_prediction": capacity,
        "limitations": [
            "The behavior and sensor layers are exploratory repository policies, not validated py-mgipsim population components.",
            "The broad nine-metric gate is only a smoke test and does not establish distribution fit.",
            "Only 20 fixed upstream patients and two calendars were evaluated.",
            "No joint posterior population, illness, therapy changes, missingness, or forecasting utility was tested.",
        ],
    }
    failed = [
        row["metric"]
        for row in gate["metrics"]
        if row["metric"] in KEY_METRICS and not row["inside"]
    ]
    report["realism_gate"]["failed_metrics"] = failed
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "experiment": report["experiment"],
                "realism_passed": gate["passed"],
                "failed_metrics": failed,
                "variability": variability,
                "saturation": saturation_result,
                "second_calendar": separation,
                "capacity_prediction": capacity,
            },
            indent=2,
        )
    )
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    sys.exit(main())
