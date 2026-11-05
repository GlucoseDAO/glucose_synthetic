"""Scientific checks for constrained response fitting and discrete treatment."""
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from synthetic.hovorka_hybrid.calibrated import (
    TreatmentProfile, calendar_v2, clipped_log_normalizer, constrain_response,
    fit_treatment, make_integrator_v2, policy_array,
)
from synthetic.hovorka_hybrid.model import ClinicalProfile, MMOL_PER_GRAM, STEPS, anchor_body, initial_states


def test_bounded_food_process_has_exact_stationary_mean_normalization():
    a, sd = np.log(2), .6
    middle = quad(lambda z: np.exp(z)*norm.pdf(z, scale=sd), -a, a)[0]
    expected = np.exp(-a)*norm.cdf(-a/sd) + middle + np.exp(a)*norm.sf(a/sd)
    assert np.isclose(clipped_log_normalizer(sd), expected, rtol=1e-12)
    assert clipped_log_normalizer(0) == 1


def test_treatment_fit_excludes_later_doses_and_preserves_expected_meal_budget():
    n = 28*STEPS
    dates = np.datetime64("2020-01-01", "us") + np.arange(n)*np.timedelta64(5, "m")
    carbs, bolus = np.zeros(n), np.zeros(n)
    for day in range(28):
        for step in (90, 150, 225):
            carbs[day*STEPS+step], bolus[day*STEPS+step] = 40., 2.
    f = pl.DataFrame({"id": ["A"]*n, "date": dates, "carbs": carbs, "bolus": bolus})
    profile = ClinicalProfile("A", .5, 120., 120., 1., 120.)
    policies, fit = fit_treatment([f], [profile])
    modified = f.with_columns(pl.when(pl.int_range(pl.len()) >= 14*STEPS).then(1000.)
                             .otherwise(pl.col("bolus")).alias("bolus"))
    policies2, fit2 = fit_treatment([modified], [profile])
    assert policies == policies2 and fit == fit2
    p = policies[0]
    assert np.isclose(120*.88/p.carb_ratio, p.bolus_day*p.meal_fraction)


def test_new_calendar_conserves_food_and_quantizes_actual_delivered_doses():
    profile = ClinicalProfile("A", .5, 0., 120., 0., 120.)
    policy = TreatmentProfile("A", 10., 8., .7, 12., 12, 1.5)
    slow, logged, doses, actual = calendar_v2([profile], [policy], 20, 42,
                                             {"day_log_carb_phi": .4, "day_log_carb_sd": .6})
    assert logged.sum() == 0 and actual.sum() > 0 and doses.sum() > 0
    np.testing.assert_allclose(slow.sum()*5/MMOL_PER_GRAM, actual.sum())
    np.testing.assert_allclose(doses/.05, np.round(doses/.05), atol=1e-12)


def test_constrained_core_and_discrete_controller_numerics_and_causality():
    pytest.importorskip("numba")
    upstream = Path("data/cache/py-mgipsim")
    if not upstream.exists():
        pytest.skip("Explicit upstream checkout unavailable")
    from synthetic.py_mgipsim.capacity_probe import load_patients
    from synthetic.py_mgipsim.posterior import runtime, run
    rt = runtime(upstream)
    profile = ClinicalProfile("A", .8, 120., 120., 1., 120.)
    anchored, _ = anchor_body(rt.model, load_patients(upstream)[0], profile, "test")
    original = anchored.parameters.copy()
    for axes in ((.25, .6, .6), (.5, 1., 1.), (1., 1., 1.)):
        p, info = constrain_response(rt, anchored, axes)
        assert info["equilibrium_residual"] < 1e-8
        assert p.basal_units_per_hour == anchored.basal_units_per_hour
        assert p.parameters[2] == anchored.parameters[2]
    np.testing.assert_array_equal(anchored.parameters, original)
    p, _ = constrain_response(rt, anchored, (.5, .6, .6))
    engine = make_integrator_v2(rt.model.model)
    state = initial_states(rt, [p])
    slow = np.zeros((1, STEPS))
    slow[:, 72:75] = 40*MMOL_PER_GRAM/15
    doses = np.zeros_like(slow)
    doses[:, 69] = .25
    zero = np.zeros_like(slow)
    policy = policy_array([TreatmentProfile("A", 10, 8, .7, 12, 6, 1.5)])
    args = (state, p.parameters[None], slow, zero, doses, zero, zero,
            np.array([.8]), np.array([50.]), np.array([120.]), policy)
    output = engine(*args, False, 1., False)
    fine = engine(*args, False, .5, False)
    forcing = np.zeros((1, 5, 1440))
    forcing[:, 1] = np.repeat(slow, 5, axis=1)
    forcing[:, 2] = p.parameters[15]
    forcing[:, 3] = .8*1000/60
    forcing[:, 3, ::5] += doses*1000
    expected, _, _ = run(rt, [p], forcing, np.zeros((1, 1, 2)))
    assert np.max(np.abs(output[1]-expected)) < 1e-7
    assert np.max(np.abs(output[1]-fine[1])) < .1

    # A future meal may alter later corrections, never previously emitted data.
    zero = np.zeros((1, 3*STEPS))
    common = (state, p.parameters[None], zero, zero, zero, zero, zero,
              np.array([.8]), np.array([50.]), np.array([120.]), policy)
    baseline = engine(*common)
    future_actual, future_slow = zero.copy(), zero.copy()
    future_actual[:, 400] = 120
    future_slow[:, 400:403] = 120*MMOL_PER_GRAM/15
    changed = engine(state, p.parameters[None], future_slow, zero, zero, future_actual, zero,
                     np.array([.8]), np.array([50.]), np.array([120.]), policy)
    for a, b in zip(baseline[:5], changed[:5]):
        np.testing.assert_array_equal(a[:, :400], b[:, :400])
    corrections = np.flatnonzero(changed[3][0] > 0)
    assert len(corrections) > 0
    assert np.all(np.diff(corrections) >= 6)
    np.testing.assert_allclose(changed[3]/.05, np.round(changed[3]/.05), atol=1e-10)
