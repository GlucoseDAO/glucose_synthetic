from datetime import datetime, timedelta

import numpy as np
import polars as pl

from synthetic.replay_bg.screen import calendar_separation, upstream_data
from synthetic.replay_bg.held_week import score
from synthetic.py_mgipsim.free_living_probe import capacity_prediction
from synthetic.roy_parker.challenges import exercise_trial, ffa_trial
from synthetic.mechanistic_components.delay_challenge import simulate
from synthetic.mechanistic_components.edes_meal_challenge import gut_challenge


def test_replay_units_and_labels_only_for_observed_meals():
    frame = pl.DataFrame({"date":[datetime(2021,1,1,8),datetime(2021,1,1,12)],
        "CGM":[100.,110.],"basal":[.05,.10],"bolus":[1.,0.],"carbs":[20.,0.]})
    data = upstream_data(frame)
    np.testing.assert_allclose(data["basal"],[.01,.02])
    np.testing.assert_allclose(data["bolus"],[.2,0])
    np.testing.assert_allclose(data["cho"],[4.,0.])
    assert data["cho_label"].tolist() == ["B",""]


def test_calendar_comparison_uses_matched_sample_sizes():
    rng = np.random.default_rng(3)
    days = [datetime(2021,1,1)+timedelta(days=i) for i in range(40)]
    a = pl.DataFrame({"id":["p"]*40,"day":days,"mean_g":rng.normal(150,15,40),
                     "tbr70":rng.uniform(0,5,40),"tar250":rng.uniform(0,8,40)})
    b = pl.DataFrame({"id":["p"]*40,"day":days,"mean_g":rng.normal(150,15,40),
                     "tbr70":rng.uniform(0,5,40),"tar250":rng.uniform(0,8,40)})
    result = calendar_separation(a,b,seed=42,sample_days=10)
    assert result["n_people"] == 1
    assert result["sample_days_each"] == 10
    assert np.isfinite(result["median_ratio_to_within_calendar_floor"])
    assert result == calendar_separation(a,b,seed=42,sample_days=10)
    a = a.with_columns(pl.lit("patient_calendar_7").alias("id"))
    b = b.with_columns(pl.lit("patient_calendar_29").alias("id"))
    assert calendar_separation(a,b,seed=42,sample_days=10)["n_people"] == 1


def test_capacity_arithmetic_does_not_qualify_exploratory_calendars():
    result = capacity_prediction({"useful_days":30,"curve":[]},
                                 {"calendars_clear_1_25":9},20)
    assert result["one_calendar_nominal_rows"] == 20*30*288
    assert result["exploratory_two_calendar_nominal_rows"] == 29*30*288
    assert result["qualified_distinct_users"] is None


def test_exercise_short_bout_recovers_and_increases_fluxes():
    rest = exercise_trial(0.)
    active = exercise_trial(42.)
    np.testing.assert_allclose(rest[2],80.,atol=1e-8)
    assert active[2,105] < rest[2,105]
    assert active[3,105] > 0 and active[4,105] > 0
    assert abs(active[2,-1]-80.) < .01


def test_fatty_acid_feedback_changes_glucose_response():
    baseline = ffa_trial(stimulation=False)
    coupled = ffa_trial()
    uncoupled = ffa_trial(effect=False)
    np.testing.assert_allclose(baseline[2],98.,atol=1e-8)
    assert np.isfinite(coupled).all() and coupled.min() >= 0
    assert np.max(np.abs(coupled[2]-uncoupled[2])) > 1.


def test_delay_method_converges_and_delay_changes_transient():
    _,glucose,_ = simulate()
    _,fine,_ = simulate(dt=.125)
    _,instant,_ = simulate(uptake_delay_min=0.,liver_delay_min=0.)
    assert np.isfinite(glucose).all() and glucose.min()>0
    assert np.max(np.abs(glucose-fine[::2])) < .1
    assert np.max(np.abs(glucose-instant)) > 1.


def test_edes_meal_absorption_conserves_mass():
    _,values = gut_challenge()
    assert np.all(np.diff(values[1]) >= -1e-8)
    assert abs(values[1,-1] - 50.) < .001


def test_held_week_score_ignores_missing_glucose():
    result = score(np.array([100.,np.nan,50.]),np.array([110.,200.,40.]))
    assert result["n"] == 2
    np.testing.assert_allclose(result["mard"],15.)
    assert result["mae"] == 10.
