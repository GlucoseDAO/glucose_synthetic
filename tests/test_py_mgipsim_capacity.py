from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from synthetic.py_mgipsim.capacity_probe import (
    PARAMETER_NAMES,
    Patient,
    load_patients,
    response_geometry,
    standardized_geometry,
)
from synthetic.py_mgipsim.free_living_probe import to_frame


def test_load_patients_uses_documented_parameter_order(tmp_path: Path) -> None:
    patient_dir = (
        tmp_path
        / "pymgipsim"
        / "VirtualPatient"
        / "Models"
        / "T1DM"
        / "ExtHovorka"
        / "Patients"
    )
    patient_dir.mkdir(parents=True)
    payload = {
        "model_parameters": {
            name: float(index + 1) for index, name in enumerate(PARAMETER_NAMES)
        },
        "demographic_info": {"basal": 0.8, "carb_insulin_ratio": 12.0},
    }
    (patient_dir / "Patient_1.json").write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    patient = load_patients(tmp_path)[0]

    assert patient.name == "Patient_1"
    assert patient.parameters.tolist() == list(
        np.arange(1, len(PARAMETER_NAMES) + 1, dtype=float)
    )


def test_geometry_excludes_constant_columns() -> None:
    values = np.asarray(
        [
            [1.0, 4.0, 2.0],
            [2.0, 4.0, 4.0],
            [3.0, 4.0, 8.0],
        ]
    )
    parameter_values = np.ones((3, len(PARAMETER_NAMES)))
    parameter_values[:, :3] = values

    parameter_result = standardized_geometry(parameter_values)
    response_result = response_geometry(values, ["a", "constant", "b"])

    assert parameter_result["varying_columns"] == 2
    assert response_result["varying_fingerprints"] == ["a", "b"]
    assert response_result["constant_fingerprints"] == ["constant"]


def test_free_living_frame_exports_basal_per_five_minutes() -> None:
    parameters = np.ones(len(PARAMETER_NAMES), dtype=float)
    patient = Patient(
        name="Patient_1",
        parameters=parameters,
        basal_units_per_hour=1.2,
        carb_insulin_ratio=12.0,
    )
    glucose = np.full((1, 288), 100.0)
    minute_events = np.zeros((1, 1_440))

    frame = to_frame(
        [patient],
        glucose,
        minute_events,
        minute_events,
        days=1,
        seed=7,
    )

    assert np.isclose(frame["basal"][0], 0.1)
    assert np.isclose(float(frame["basal"].sum()), 28.8)
