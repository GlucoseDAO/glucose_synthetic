"""Stage-0 capacity probe for py-mgipsim's extended Hovorka population.

This module calls an explicit upstream checkout. It does not copy or vendor
py-mgipsim's GPL-3.0 implementation into this repository.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

MINUTES = 8 * 60
EVENT_MINUTE = 120
MEAL_BOLUS_MINUTE = 105
MEAL_DURATION_MINUTES = 15
EXERCISE_DURATION_MINUTES = 45
MEAL_GRAMS = 60.0
INSULIN_CHALLENGE_UNITS = 2.0
MMOLL_TO_MGDL = 18.0182
GRAMS_PER_MOLE_GLUCOSE = 180.156

PARAMETER_NAMES = (
    "kb1",
    "kb2",
    "kb3",
    "EGP0",
    "ke",
    "F01",
    "AG",
    "tmaxI",
    "tmaxG",
    "p3",
    "p4",
    "p5",
    "beta",
    "a",
    "BW",
    "HRrest",
    "HRmax",
    "VG",
    "VI",
    "VT_HRR",
    "k12",
    "ka1",
    "ka2",
    "ka3",
    "aSI",
    "b",
    "c",
    "dSI",
    "tsub",
    "p1",
    "p2",
    "p6",
    "p7",
    "p8",
    "tmaxGFast",
)


@dataclass(frozen=True)
class Patient:
    name: str
    parameters: np.ndarray
    basal_units_per_hour: float
    carb_insulin_ratio: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--upstream",
        type=Path,
        required=True,
        help="Checkout of https://github.com/illinoistech-itm/py-mgipsim",
    )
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


def load_patients(upstream: Path) -> list[Patient]:
    patient_dir = (
        upstream
        / "pymgipsim"
        / "VirtualPatient"
        / "Models"
        / "T1DM"
        / "ExtHovorka"
        / "Patients"
    )
    files = sorted(patient_dir.glob("Patient_*.json"), key=_patient_number)
    if not files:
        raise FileNotFoundError(f"No extended Hovorka patients found in {patient_dir}")

    patients: list[Patient] = []
    for path in files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw_parameters = payload["model_parameters"]
        missing = set(PARAMETER_NAMES) - set(raw_parameters)
        if missing:
            raise ValueError(f"{path.name} lacks parameters: {sorted(missing)}")
        demographics = payload["demographic_info"]
        patients.append(
            Patient(
                name=path.stem,
                parameters=np.asarray(
                    [raw_parameters[name] for name in PARAMETER_NAMES],
                    dtype=float,
                ),
                basal_units_per_hour=float(demographics["basal"]),
                carb_insulin_ratio=float(demographics["carb_insulin_ratio"]),
            )
        )
    return patients


def _patient_number(path: Path) -> int:
    return int(path.stem.rsplit("_", 1)[1])


def standardized_geometry(values: np.ndarray) -> dict[str, Any]:
    varying = np.ptp(values, axis=0) > 1e-12
    selected = values[:, varying]
    z = (selected - selected.mean(axis=0)) / selected.std(axis=0)
    singular = np.linalg.svd(z, full_matrices=False, compute_uv=False)
    eigenvalues = singular**2 / max(len(z) - 1, 1)
    shares = eigenvalues / eigenvalues.sum()
    participation_ratio = float(1.0 / np.square(shares).sum())
    cumulative = np.cumsum(shares)
    distances = np.linalg.norm(z[:, None, :] - z[None, :, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    return {
        "rows": int(values.shape[0]),
        "columns": int(values.shape[1]),
        "varying_columns": int(varying.sum()),
        "constant_columns": [
            name for name, is_varying in zip(PARAMETER_NAMES, varying, strict=True) if not is_varying
        ],
        "matrix_rank": int(np.linalg.matrix_rank(z)),
        "participation_ratio": participation_ratio,
        "components_for_90_percent_variance": int(np.searchsorted(cumulative, 0.90) + 1),
        "components_for_95_percent_variance": int(np.searchsorted(cumulative, 0.95) + 1),
        "nearest_neighbor_distance": _quantiles(distances.min(axis=1)),
    }


def _quantiles(values: np.ndarray) -> dict[str, float]:
    return {
        "min": float(np.min(values)),
        "p10": float(np.percentile(values, 10)),
        "median": float(np.median(values)),
        "p90": float(np.percentile(values, 90)),
        "max": float(np.max(values)),
    }


def add_upstream_to_path(upstream: Path) -> None:
    resolved = str(upstream.resolve())
    if resolved not in sys.path:
        sys.path.insert(0, resolved)


def build_inputs(
    patients: list[Patient],
    scenario: str,
) -> np.ndarray:
    n = len(patients)
    inputs = np.zeros((n, 5, MINUTES), dtype=float)
    basal = np.asarray([patient.basal_units_per_hour for patient in patients])
    inputs[:, 3, :] = basal[:, None] * 1000.0 / 60.0
    resting_hr = np.asarray([patient.parameters[15] for patient in patients])
    inputs[:, 2, :] = resting_hr[:, None]

    if scenario == "meal":
        meal_mmol = MEAL_GRAMS * 1000.0 / GRAMS_PER_MOLE_GLUCOSE
        inputs[:, 1, EVENT_MINUTE : EVENT_MINUTE + MEAL_DURATION_MINUTES] = (
            meal_mmol / MEAL_DURATION_MINUTES
        )
        ratios = np.asarray([patient.carb_insulin_ratio for patient in patients])
        inputs[:, 3, MEAL_BOLUS_MINUTE] += (MEAL_GRAMS / ratios) * 1000.0
    elif scenario == "insulin":
        inputs[:, 3, EVENT_MINUTE] += INSULIN_CHALLENGE_UNITS * 1000.0
    elif scenario == "exercise":
        maximum_hr = np.asarray([patient.parameters[16] for patient in patients])
        moderate_hr = resting_hr + 0.5 * (maximum_hr - resting_hr)
        inputs[
            :,
            2,
            EVENT_MINUTE : EVENT_MINUTE + EXERCISE_DURATION_MINUTES,
        ] = moderate_hr[:, None]
    elif scenario != "fasting":
        raise ValueError(f"Unknown scenario: {scenario}")
    return inputs


def simulate(
    patients: list[Patient],
    inputs: np.ndarray,
    model_class: type[Any],
    parameters_class: type[Any],
    inputs_class: type[Any],
    signal_class: type[Any],
) -> np.ndarray:
    minutes = inputs.shape[2]
    model = model_class(sampling_time=1)
    model.parameters = parameters_class(
        np.stack([patient.parameters for patient in patients])
    )
    signals = []
    for input_index in range(inputs.shape[1]):
        signal = signal_class()
        signal.sampled_signal = inputs[:, input_index, :]
        signals.append(signal)
    model.inputs = inputs_class(*signals)
    model.preprocessing()

    states = np.empty(
        (len(patients), model.initial_conditions.as_array.shape[1], minutes),
        dtype=float,
    )
    states[:, :, 0] = model.initial_conditions.as_array
    derivative: Callable[..., np.ndarray] = getattr(model.model, "py_func", model.model)
    parameters = model.parameters.as_array
    for minute in range(1, minutes):
        previous = states[:, :, minute - 1].copy()
        forcing = inputs[:, :, minute - 1]
        k1 = derivative(previous, float(minute), parameters, forcing)
        k2 = derivative(previous + 0.5 * k1, float(minute) + 0.5, parameters, forcing)
        k3 = derivative(previous + 0.5 * k2, float(minute) + 0.5, parameters, forcing)
        k4 = derivative(previous + k3, float(minute) + 1.0, parameters, forcing)
        states[:, :, minute] = previous + (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
    return states[:, model.output_state, :] * MMOLL_TO_MGDL


def response_fingerprints(
    fasting: np.ndarray,
    meal: np.ndarray,
    insulin: np.ndarray,
    exercise: np.ndarray,
) -> tuple[np.ndarray, list[str], list[dict[str, Any]]]:
    event_slice = slice(EVENT_MINUTE, None)
    fingerprint_names = [
        "fasting_end_mgdl",
        "meal_peak_rise_mgdl",
        "meal_auc_above_fasting_mgdl_min",
        "meal_minutes_to_peak",
        "insulin_nadir_change_mgdl",
        "insulin_auc_below_fasting_mgdl_min",
        "exercise_nadir_change_mgdl",
        "exercise_auc_below_fasting_mgdl_min",
    ]
    rows: list[list[float]] = []
    qualifications: list[dict[str, Any]] = []
    for index in range(len(fasting)):
        baseline = float(np.median(fasting[index, EVENT_MINUTE - 30 : EVENT_MINUTE]))
        meal_delta = meal[index, event_slice] - fasting[index, event_slice]
        insulin_delta = insulin[index, event_slice] - fasting[index, event_slice]
        exercise_delta = exercise[index, event_slice] - fasting[index, event_slice]
        row = [
            float(fasting[index, -1]),
            float(np.max(meal_delta)),
            float(np.maximum(meal_delta, 0).sum()),
            float(np.argmax(meal_delta)),
            float(np.min(insulin_delta)),
            float(np.maximum(-insulin_delta, 0).sum()),
            float(np.min(exercise_delta)),
            float(np.maximum(-exercise_delta, 0).sum()),
        ]
        rows.append(row)
        all_glucose = np.concatenate(
            [fasting[index], meal[index], insulin[index], exercise[index]]
        )
        qualifications.append(
            {
                "finite": bool(np.isfinite(all_glucose).all()),
                "glucose_within_20_600_mgdl": bool(
                    np.isfinite(all_glucose).all()
                    and np.min(all_glucose) >= 20.0
                    and np.max(all_glucose) <= 600.0
                ),
                "fasting_stable_within_10_mgdl": abs(row[0] - baseline) <= 10.0,
                "meal_rise_at_least_10_mgdl": row[1] >= 10.0,
                "insulin_lowers_at_least_5_mgdl": row[4] <= -5.0,
                "moderate_exercise_lowers_at_least_5_mgdl": row[6] <= -5.0,
            }
        )
    return np.asarray(rows), fingerprint_names, qualifications


def response_geometry(
    fingerprints: np.ndarray,
    names: list[str],
) -> dict[str, Any]:
    varying = np.ptp(fingerprints, axis=0) > 1e-9
    selected = fingerprints[:, varying]
    z = (selected - selected.mean(axis=0)) / selected.std(axis=0)
    singular = np.linalg.svd(z, full_matrices=False, compute_uv=False)
    eigenvalues = singular**2 / max(len(z) - 1, 1)
    shares = eigenvalues / eigenvalues.sum()
    distances = np.linalg.norm(z[:, None, :] - z[None, :, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    return {
        "fingerprint_names": names,
        "varying_fingerprints": [
            name for name, is_varying in zip(names, varying, strict=True) if is_varying
        ],
        "constant_fingerprints": [
            name for name, is_varying in zip(names, varying, strict=True) if not is_varying
        ],
        "fingerprints": [
            {name: float(value) for name, value in zip(names, row, strict=True)}
            for row in fingerprints
        ],
        "matrix_rank": int(np.linalg.matrix_rank(z)),
        "participation_ratio": float(1.0 / np.square(shares).sum()),
        "components_for_90_percent_variance": int(
            np.searchsorted(np.cumsum(shares), 0.90) + 1
        ),
        "nearest_neighbor_distance": _quantiles(distances.min(axis=1)),
    }


def main() -> None:
    args = parse_args()
    upstream = args.upstream.resolve()
    patients = load_patients(upstream)
    add_upstream_to_path(upstream)

    try:
        from pymgipsim.InputGeneration.signal import Signal
        from pymgipsim.VirtualPatient.Models.T1DM.ExtHovorka.Inputs import Inputs
        from pymgipsim.VirtualPatient.Models.T1DM.ExtHovorka.Model import Model
        from pymgipsim.VirtualPatient.Models.T1DM.ExtHovorka.Parameters import Parameters
    except ImportError as exc:
        raise RuntimeError(
            "The upstream model requires numba. Run this probe with "
            "`uv run --with numba python -m synthetic.py_mgipsim.capacity_probe ...`."
        ) from exc

    scenario_outputs = {
        scenario: simulate(
            patients,
            build_inputs(patients, scenario),
            Model,
            Parameters,
            Inputs,
            Signal,
        )
        for scenario in ("fasting", "meal", "insulin", "exercise")
    }
    fingerprints, names, qualifications = response_fingerprints(**scenario_outputs)
    pass_by_rule = {
        rule: int(sum(bool(row[rule]) for row in qualifications))
        for rule in qualifications[0]
    }
    all_rules_passed = sum(all(row.values()) for row in qualifications)

    parameter_values = np.stack([patient.parameters for patient in patients])
    report = {
        "model": "py-mgipsim T1DM.ExtHovorka",
        "upstream_repository": "https://github.com/illinoistech-itm/py-mgipsim",
        "upstream_commit": upstream_commit(upstream),
        "upstream_license": "GPL-3.0",
        "probe_scope": "deterministic Stage-0 parameter and controlled-response screen",
        "population": {
            "bundled_patients": len(patients),
            "patient_names": [patient.name for patient in patients],
            "nominal_rows_at_30_days_5_minutes": len(patients) * 30 * 288,
            "parameter_geometry": standardized_geometry(parameter_values),
        },
        "challenge": {
            "duration_minutes": MINUTES,
            "meal_grams": MEAL_GRAMS,
            "meal_duration_minutes": MEAL_DURATION_MINUTES,
            "meal_bolus": "patient carb-insulin ratio, 15 minutes before meal",
            "insulin_challenge_units": INSULIN_CHALLENGE_UNITS,
            "exercise": "45 minutes at 50% heart-rate reserve",
            "response_geometry": response_geometry(fingerprints, names),
            "qualification": {
                "patients_passing_all_exploratory_rules": int(all_rules_passed),
                "patients_total": len(patients),
                "pass_by_rule": pass_by_rule,
                "per_patient": [
                    {"patient": patient.name, **row}
                    for patient, row in zip(patients, qualifications, strict=True)
                ],
            },
        },
        "decision": {
            "ready_for_large_corpus": False,
            "reason": (
                "The upstream release supplies only 20 fixed patients. This probe has "
                "no calibrated posterior population, same-person stochastic floor, "
                "free-living realism audit, long-stay saturation test, or forecast-utility result."
            ),
            "next_gate": (
                "Build and validate a joint posterior over identifiable patient axes, "
                "screen at least 500 draws, and require at least 80% physiological acceptance "
                "plus at least 100 response profiles separated above a repeated-calendar floor."
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["population"], indent=2))
    print(json.dumps(report["challenge"]["qualification"], indent=2))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
