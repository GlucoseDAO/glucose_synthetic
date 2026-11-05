"""Scientific invariants of the likelihood-free population experiment."""
import numpy as np
import pytest
import polars as pl

from synthetic.py_mgipsim.posterior import (
    daily_latents, draw_population, read_people, transform_parameters, weights_from_distances,
)
from synthetic.py_mgipsim.capacity_probe import Patient


def test_joint_transform_preserves_unfitted_body_and_relative_sensitivities():
    base = np.arange(1., 36.)
    changed = transform_parameters(base, np.log([2., 3., 4., 5.]))
    np.testing.assert_allclose(changed[:3] / base[:3], 2.)
    np.testing.assert_allclose(changed[[7, 8, 34, 3]] / base[[7, 8, 34, 3]], [3., 4., 4., 5.])
    fixed = [i for i in range(35) if i not in (0, 1, 2, 3, 7, 8, 34)]
    np.testing.assert_array_equal(changed[fixed], base[fixed])
    np.testing.assert_array_equal(base, np.arange(1., 36.))


def test_importance_weights_are_stable_and_exclude_failed_solver_particles():
    weights = weights_from_distances(np.array([10000., 10002., np.inf, np.nan]))
    np.testing.assert_allclose(weights[:2], [1/(1+np.exp(-1)), 1/(1+np.exp(1))])
    np.testing.assert_array_equal(weights[2:], 0.)
    with pytest.raises(ValueError, match="No valid"):
        weights_from_distances(np.array([np.inf, np.nan]))


def test_daily_process_has_stationary_scale_correlation_and_persistent_memory():
    values = daily_latents(30000, 27)
    np.testing.assert_allclose(values.std(axis=0), [.35, .25], rtol=.04)
    np.testing.assert_allclose(np.corrcoef(values.T)[0, 1], .4, atol=.03)
    np.testing.assert_allclose(np.corrcoef(values[:-1,0], values[1:,0])[0,1], .7, atol=.02)
    np.testing.assert_array_equal(daily_latents(10, 27), daily_latents(10, 27))
    np.testing.assert_array_equal(daily_latents(10, 27, False), np.zeros((10, 2)))


def test_real_selection_keeps_source_id_identity_and_missing_cgm(tmp_path):
    dates = np.datetime64("2020-01-01", "us") + np.arange(3*288)*np.timedelta64(5,"m")
    glucose = np.full(3*288,120.)
    glucose[10] = np.nan
    data = pl.concat([pl.DataFrame({"date":dates,"id":["1"]*len(dates),"source_file":[source]*len(dates),
            "CGM":glucose,"basal":np.full(len(dates),.05),"bolus":np.zeros(len(dates)),
            "carbs":np.ones(len(dates))}) for source in ("A","B")])
    path = tmp_path/"real.parquet"
    data.write_parquet(path)
    people, selection = read_people(path,2,2,27)
    assert set(selection["selected_ids"]) == {"A:1","B:1"}
    assert all(p.height == 2*288 for p in people)
    assert all(p["CGM"].is_nan().sum() == 1 for p in people)


def test_sparse_meal_logging_preserves_expected_daily_budget():
    n = 3*288
    dates = np.datetime64("2020-01-01","us") + np.arange(n)*np.timedelta64(5,"m")
    carbs = np.zeros(n)
    carbs[100] = 90.
    person = pl.DataFrame({"date":dates,"basal":np.full(n,.05),"carbs":carbs,"bolus":carbs/10})
    body = Patient("body",np.ones(35),.6,10.)
    posterior = [{"weight":1.,"body":0,"calibration_person":0,"log_axes":np.zeros(4)}]
    patients,policies,_ = draw_population(posterior,[body],[person],1,27)
    assert policies[0]["carbs_day"] == 30.
    assert patients[0].carb_insulin_ratio == 10.
