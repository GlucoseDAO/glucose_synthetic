"""Causal, unit and physiological invariants of the new composition."""
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from synthetic.hovorka_hybrid.model import (
    ClinicalProfile, MMOL_PER_GRAM, STEPS, anchor_body, calendar, equilibrium_check,
    fit_profiles, initial_states, make_integrator,
)
from synthetic.py_mgipsim.capacity_probe import Patient, load_patients


def test_anchor_couples_basal_and_all_insulin_action_gains():
    class Model:
        @staticmethod
        def get_basal_equilibrium(parameters, glucose):
            return np.array([1000 / 60])
    body = Patient("body", np.ones(35), 1., 10.)
    profile = ClinicalProfile("cal", .5, 100., 100., 1., 120.)
    anchored, info = anchor_body(Model, body, profile, "new")
    np.testing.assert_allclose(anchored.parameters[:3], 2.)
    np.testing.assert_allclose(anchored.parameters[3:], 1.)
    np.testing.assert_allclose(body.parameters, 1.)
    assert anchored.basal_units_per_hour == .5
    assert anchored.carb_insulin_ratio == 20
    assert info["si_scale"] == 2


def test_calendar_conserves_actual_food_and_does_not_erase_unlogged_meals():
    profiles = [ClinicalProfile("unlogged", .5, 0., 120., 0., 120.),
                ClinicalProfile("logged", .5, 120., 120., 1., 120.)]
    patients = [Patient(str(i), np.ones(35), .5, 10.) for i in range(2)]
    fit = {"day_log_carb_phi": .3, "day_log_carb_sd": .2}
    a = calendar(profiles, patients, 10, 17, fit)
    b = calendar(profiles, patients, 10, 17, fit)
    for left, right in zip(a, b):
        np.testing.assert_array_equal(left, right)
    slow, logged, doses, actual = a
    np.testing.assert_allclose(slow.sum(axis=1) * 5 / MMOL_PER_GRAM, actual.sum(axis=1))
    assert actual[0].sum() > 0 and doses[0].sum() > 0
    assert logged[0].sum() == 0
    np.testing.assert_array_equal(logged[1], actual[1])
    assert np.all(doses >= 0)


def test_profile_fit_uses_first_14_days_and_keeps_missing_diaries_distinct():
    n = 28 * STEPS
    dates = np.datetime64("2020-01-01", "us") + np.arange(n) * np.timedelta64(5, "m")
    meals = np.zeros(n)
    meals[np.arange(28)*STEPS+100] = 120
    base = pl.DataFrame({"id": ["A"]*n, "date": dates, "CGM": np.full(n, 130.),
                         "basal": np.full(n, .05), "carbs": meals})
    absent = base.with_columns(pl.lit("B").alias("id"), pl.lit(0.).alias("carbs"))
    profiles, fit = fit_profiles([base, absent])
    changed = base.with_columns(pl.when(pl.int_range(pl.len()) >= 14*STEPS).then(9999.)
                                .otherwise(pl.col("carbs")).alias("carbs"))
    profiles2, fit2 = fit_profiles([changed, absent])
    assert profiles == profiles2 and fit == fit2
    assert profiles[1].actual_carbs_day == 120 and profiles[1].logging_probability == 0
    assert fit["profiles_using_fallback"] == 1


def test_numerical_core_equilibrium_convergence_and_future_input_causality():
    pytest.importorskip("numba")
    upstream = Path("data/cache/py-mgipsim")
    if not upstream.exists():
        pytest.skip("Explicit external upstream checkout unavailable")
    from synthetic.py_mgipsim.posterior import runtime
    from synthetic.hovorka_hybrid.screen import solver_check
    rt = runtime(upstream)
    body = load_patients(upstream)[0]
    profile = ClinicalProfile("test", .8, 120., 120., 1., 120.)
    patient, _ = anchor_body(rt.model, body, profile, "test")
    assert equilibrium_check(rt, [patient])["passed"]
    initial = initial_states(rt, [patient])
    engine = make_integrator(rt.model.model)
    assert solver_check(rt, engine, patient, initial)["passed"]
    steps = 2 * STEPS
    slow = np.zeros((1, steps))
    common = (np.zeros_like(slow), np.zeros_like(slow), np.zeros_like(slow),
              np.array([.8]), np.array([50.]), np.array([120.]), True)
    first = engine(initial, patient.parameters[None], slow, *common)
    future = slow.copy()
    future[:, 400:403] = 40 * MMOL_PER_GRAM / 15
    second = engine(initial, patient.parameters[None], future, *common)
    for left, right in zip(first[:5], second[:5]):
        np.testing.assert_array_equal(left[:, :400], right[:, :400])
    assert np.max(np.abs(first[1][:, 401:] - second[1][:, 401:])) > 5
