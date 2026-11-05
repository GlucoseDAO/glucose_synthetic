from __future__ import annotations

import numpy as np

from synthetic.hovorka_deichmann.capacity_probe import (
    parameter_geometry,
    results_to_frame,
)


def test_parameter_geometry_ignores_constant_parameters() -> None:
    draws = [
        {"a": float(index), "b": float(index * index), "constant": 5.0}
        for index in range(1, 7)
    ]

    result = parameter_geometry(draws)

    assert result["numeric_parameters"] == 3
    assert result["varying_parameters"] == 2
    assert result["varying_parameter_names"] == ["a", "b"]


def test_results_to_frame_converts_upstream_units() -> None:
    points = 1_441
    insulin = np.full(points, 20.0)
    insulin[100:103] += 1_000.0
    carbs = np.zeros(points)
    carbs[120:123] = 10_000.0
    results = {
        0: {
            "days": {
                0: {
                    "blood_glucose": np.full(points, 5.5),
                    "insulin_mU_min": insulin,
                    "cho_mg_min": carbs,
                }
            }
        }
    }

    frame = results_to_frame(results, days=1, seed=7)

    assert frame.height == 288
    assert np.isclose(frame["CGM"][0], 5.5 * 18.0182)
    assert np.isclose(frame["basal"][0], 0.1)
    assert np.isclose(float(frame["bolus"].sum()), 3.0)
    assert np.isclose(float(frame["carbs"].sum()), 30.0)
