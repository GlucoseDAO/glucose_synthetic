"""The synthetic cohort's behaviour knobs do what their names say. Needs simglucose; skipped without it."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
import pytest

pytest.importorskip("simglucose")

from synthetic.generators.uva_padova import Tuning, _simulate_task  # noqa: E402

START = "2024-01-01T00:00:00"
V1_CONFIG = Path(__file__).resolve().parents[1] / "docs" / "synthetic" / "generator_config_v1.json"


def _one_day(**knobs):
    base = Tuning(loop_fraction=0.0, autobolus_fraction=0.0, miss_bolus_prob=[0.0, 0.0], dropouts_per_day=0.0)
    values = {**base.to_json(), **knobs}
    frame, person = _simulate_task((0, 3, 2, values, START))
    return frame, person


def test_a_person_who_logs_no_meals_still_gets_meal_boluses():
    frame, person = _one_day(log_prob=[0.0, 0.0], dose_factor=[1.0, 1.0])
    assert person["log_prob"] == 0.0
    assert frame["carbs"].sum() < 40.0  # only rescue carbohydrates can be logged, and half of those at most
    assert frame["bolus"].sum() > 5.0


def test_a_person_who_logs_every_meal_writes_down_about_what_they_counted():
    frame, _ = _one_day(log_prob=[1.0, 1.0], carb_count_sigma=[0.0, 0.0])
    assert 80.0 < frame["carbs"].sum() < 600.0  # two days of meals, noisy in size


def test_dose_factor_zero_gives_no_meal_or_correction_bolus():
    frame, _ = _one_day(dose_factor=[0.0, 0.0])
    assert frame["bolus"].sum() == pytest.approx(0.0, abs=1e-9)


def test_basal_is_written_in_units_per_five_minutes_and_the_cgm_in_range():
    frame, _ = _one_day()
    assert bool(frame["basal"].is_between(0.0, 3.0).all())  # U per 5 min, far below a bolus-sized number
    finite = frame.filter(pl.col("CGM").is_not_nan())
    assert bool(finite["CGM"].is_between(40.0, 400.0).all())
    step = frame["date"].diff().drop_nulls().dt.total_seconds()
    assert bool((step % 300 == 0).all())


def test_an_older_tuning_file_still_loads_and_takes_the_new_defaults():
    t = Tuning.from_json(V1_CONFIG)
    assert t.log_prob == Tuning().log_prob and t.dose_factor == Tuning().dose_factor


def test_gut_scale_slows_absorption_and_both_emptying_rates_together():
    import pandas as pd

    from synthetic.generators.uva_padova import scale_gut

    params = pd.Series({"kabs": 0.08, "kmax": 0.04, "kmin": 0.01, "BW": 70.0})
    slowed = scale_gut(params, 0.5)
    assert slowed["kabs"] == pytest.approx(0.04)
    assert slowed["kmax"] == pytest.approx(0.02)
    assert slowed["kmin"] == pytest.approx(0.005)
    assert scale_gut(params, 1.0)["kmax"] == pytest.approx(0.04)
    # The published order is preserved, including a patient whose rates were already tied.
    tied = scale_gut(pd.Series({"kabs": 0.02, "kmax": 0.01, "kmin": 0.01}), 0.5)
    assert tied["kmax"] > tied["kmin"]


def test_excess_basal_is_relabelled_as_boluses_without_changing_the_total():
    from synthetic.generators.uva_padova import split_excess_basal

    assert split_excess_basal(0.02, 0.01, 0.0, 0.0) == (0.02, 0.0, 0.0)
    basal = bolus = 0.0
    bucket = 0.0
    for _ in range(200):
        rate, emit, bucket = split_excess_basal(0.03, 0.01, bucket, 0.5)
        basal += rate
        bolus += emit
    assert basal + bolus + bucket == pytest.approx(0.03 * 200)
    assert bolus > 0.0
    basal = bolus = bucket = 0.0
    for _ in range(200):
        rate, emit, bucket = split_excess_basal(0.03, 0.01, bucket, 0.5, share=0.5)
        basal += rate
        bolus += emit
    assert basal + bolus + bucket == pytest.approx(0.03 * 200)
    assert basal > 0.01 * 200
    # A rate at or below the schedule stays basal, including a suspension.
    assert split_excess_basal(0.0, 0.01, 0.2, 0.5) == (0.0, 0.0, 0.2)


def test_circadian_production_peaks_at_six_in_the_morning():
    from synthetic.generators.uva_padova import circadian_egp_factor

    assert circadian_egp_factor(0, 0.0) == 1.0
    assert circadian_egp_factor(6 * 60, 0.4) == pytest.approx(1.4)
    assert circadian_egp_factor(18 * 60, 0.4) == pytest.approx(0.6)
    assert circadian_egp_factor(24 * 60, 0.4) == pytest.approx(1.0)


def test_a_v2_config_without_gut_scale_keeps_the_published_gut():
    config = Path(__file__).resolve().parents[1] / "docs" / "synthetic" / "generator_config_v2.json"
    loaded = Tuning.from_json(config)
    assert loaded.gut_scale == 1.0
    assert loaded.microbolus_quantum == 0.0


def test_parameter_tables_are_read_once_per_process():
    from synthetic.generators.uva_padova import _tables

    first, _, _ = _tables()
    second, _, _ = _tables()
    assert first is second


def test_short_sensor_gaps_blank_the_inclusive_end():
    import pandas as pd

    from synthetic.generators.uva_padova import Tuning, _apply_dropouts

    tuning = Tuning(dropouts_per_day=4.0, short_gap_share=0.5)
    n = 500
    cgm = np.linspace(80.0, 180.0, n)
    other = np.arange(n, dtype=float)
    got = _apply_dropouts({"cgm": cgm.copy(), "other": other.copy()}, np.random.default_rng(5), tuning)

    table = pd.DataFrame({"cgm": cgm.copy(), "other": other.copy()})
    rng = np.random.default_rng(5)
    days = n * 5 / 1440.0
    keep = np.ones(n, dtype=bool)
    out = table.copy()
    for _ in range(rng.poisson(tuning.dropouts_per_day * days)):
        start = int(rng.integers(0, n))
        if rng.random() < tuning.short_gap_share:
            out.loc[start:start + int(rng.integers(2, 4)), "cgm"] = np.nan
        else:
            length = int(np.exp(rng.uniform(np.log(tuning.long_gap_minutes[0]), np.log(tuning.long_gap_minutes[1]))) // 5)
            keep[start:start + max(length, 4)] = False
    expected = out[keep]
    assert np.allclose(got["other"], expected["other"].to_numpy(), equal_nan=True)
    assert np.array_equal(np.isnan(got["cgm"]), np.isnan(expected["cgm"].to_numpy()))


def test_long_stay_terms_draw_nothing_while_they_are_off():
    from synthetic.generators.uva_padova import build_stay

    rng = np.random.default_rng(1)
    state = rng.bit_generator.state
    stay = build_stay(rng, 30, Tuning())
    assert rng.bit_generator.state == state
    assert np.all(stay.target_offset == 0.0)
    assert np.all(stay.basal_multiplier == 1.0)
    assert stay.activity is None
    assert not bool(stay.illness.any())


def test_insulin_need_stays_centered_and_remembers_the_previous_day():
    from synthetic.generators.uva_padova import insulin_need_series

    tuning = Tuning(need_target_sd=10.0, need_basal_log_sd=0.1, need_ar=0.5)
    offsets, mult = insulin_need_series(np.random.default_rng(0), 4000, tuning)
    assert offsets.mean() == pytest.approx(0.0, abs=0.5)
    assert mult.mean() == pytest.approx(1.0, abs=0.02)
    centered = offsets - offsets.mean()
    lag1 = float(np.dot(centered[:-1], centered[1:]) / np.dot(centered, centered))
    assert lag1 == pytest.approx(0.5, abs=0.06)
    assert float(np.corrcoef(offsets, np.log(mult))[0, 1]) < -0.98


def test_a_28_day_cycle_changes_sign_across_the_month():
    from synthetic.generators.uva_padova import insulin_need_series

    tuning = Tuning(cycle_28_amplitude=8.0)
    offsets, mult = insulin_need_series(np.random.default_rng(2), 28, tuning)
    assert offsets.max() == pytest.approx(8.0, abs=0.05)
    assert offsets.min() == pytest.approx(-8.0, abs=0.05)
    assert abs(float(offsets.mean())) < 0.5
    assert np.all(mult == 1.0)


def test_site_changes_are_held_in_blocks_and_centered():
    from synthetic.generators.uva_padova import site_factors

    factors = site_factors(np.random.default_rng(3), 90, Tuning(site_ka_log_sd=0.2, site_days=[3.0, 3.0]))
    for day in range(0, 90, 3):
        assert np.all(factors[day : day + 3] == factors[day])
    assert float(factors.std()) > 0.0
    assert float(np.exp(np.mean(np.log(factors)))) == pytest.approx(1.0, abs=0.08)


def test_illness_episodes_last_the_drawn_length():
    from synthetic.generators.uva_padova import illness_mask

    mask = illness_mask(np.random.default_rng(4), 400, Tuning(illness_per_30d=1.5, illness_days=[2.0, 2.0]))
    runs = []
    run = 0
    for day in list(mask) + [False]:
        if day:
            run += 1
        elif run:
            runs.append(run)
            run = 0
    assert runs
    assert min(runs) >= 2
    assert max(runs) <= 6  # two episodes can land against each other


def test_exercise_suspends_for_the_bout_and_then_raises_sensitivity():
    from synthetic.generators.uva_padova import _AFTER, _BOUT, exercise_activity

    tuning = Tuning(
        exercise_per_week=[7.0, 7.0],
        exercise_minutes=[60.0, 60.0],
        exercise_hour=[16.0, 16.0],
        exercise_hour_sd=0.0,
        exercise_after_hours=2.0,
    )
    activity = exercise_activity(np.random.default_rng(5), 7 * 24 * 60, tuning)
    assert activity is not None
    bouts = np.flatnonzero(activity == _BOUT)
    assert len(bouts) >= 60
    # A bout is an hour, and the following two hours are the sensitive window when nothing overlaps it.
    starts = bouts[np.diff(bouts, prepend=-2) > 1]
    quiet = [int(s) for s in starts if int(activity[s + 60 : s + 180].min()) == _AFTER and s + 180 < len(activity)]
    assert quiet
    start = quiet[0]
    assert int(activity[start:start + 60].min()) == _BOUT
    assert np.all(activity[start + 60 : start + 180] == _AFTER)


def test_weekend_meals_are_larger_and_dinner_is_later_and_a_unit_scale_is_identical():
    from synthetic.generators.uva_padova import Person, meal_plan

    person = Person(
        base_name="adult#001", loop=False, basal_factor=1.0, carb_count_sigma=0.0,
        miss_bolus_prob=0.0, bolus_delay=0.0, meal_scale=1.0, snack_prob=0.0,
        correction_threshold=250.0, target=120.0,
    )
    plain = Tuning(meal_size_sigma=0.0)
    first = meal_plan(np.random.default_rng(6), person, plain, 7, start_weekday=0)
    second = meal_plan(np.random.default_rng(6), person, plain, 7, start_weekday=0)
    assert first == second
    weekend = Tuning(meal_size_sigma=0.0, weekend_meal_scale=1.25, weekend_dinner_hours=2.0, weekend_days=[5, 6])
    moved = meal_plan(np.random.default_rng(6), person, weekend, 14, start_weekday=0)
    first = meal_plan(np.random.default_rng(6), person, plain, 14, start_weekday=0)

    def evening(plan: dict[int, float], day: int) -> int | None:
        # Snacks are off, so the only meal after 16:00 is dinner.
        hits = [minute for minute, grams in plan.items() if day * 1440 + 16 * 60 <= minute < (day + 1) * 1440 and grams >= 60]
        return max(hits) if hits else None

    assert sum(moved.values()) > sum(first.values())
    later = [
        evening(moved, day) - evening(first, day)
        for day in range(14)
        if (day % 7) in (5, 6) and evening(moved, day) is not None and evening(first, day) is not None
    ]
    assert later
    assert min(later) > 60
    same = [
        evening(moved, day) == evening(first, day)
        for day in range(14)
        if (day % 7) not in (5, 6) and evening(first, day) is not None
    ]
    assert same and all(same)


def test_v4_config_leaves_the_long_stay_terms_off():
    config = Path(__file__).resolve().parents[1] / "docs" / "synthetic" / "generator_config_v4.json"
    loaded = Tuning.from_json(config)
    assert loaded.need_target_sd == 0.0
    assert loaded.need_basal_log_sd == 0.0
    assert loaded.cycle_28_amplitude == 0.0
    assert loaded.season_amplitude == 0.0
    assert loaded.weekend_meal_scale == 1.0
    assert loaded.site_ka_log_sd == 0.0
    assert loaded.illness_per_30d == 0.0
    assert loaded.exercise_per_week == [0.0, 0.0]


def test_long_stay_terms_keep_the_sensor_inside_its_range():
    knobs = {
        "loop_fraction": 1.0,
        "need_target_sd": 12.0,
        "need_basal_log_sd": 0.08,
        "need_ar": 0.55,
        "cycle_28_amplitude": 6.0,
        "weekend_meal_scale": 1.15,
        "weekend_dinner_hours": 1.5,
        "site_ka_log_sd": 0.15,
        "illness_per_30d": 4.0,
        "exercise_per_week": [6.0, 6.0],
        "exercise_fsnc": 0.4,
        "dropouts_per_day": 0.0,
    }
    base = Tuning()
    frame, _ = _simulate_task((0, 3, 4, {**base.to_json(), **knobs}, START))
    finite = frame.filter(pl.col("CGM").is_not_nan())
    assert finite.height > 200
    assert bool(finite["CGM"].is_between(40.0, 400.0).all())
    assert bool(frame["basal"].is_between(0.0, 5.0).all())


def test_an_unknown_knob_is_refused(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text('{"not_a_knob": 1}', encoding="utf-8")
    with pytest.raises(ValueError):
        Tuning.from_json(bad)


def test_cold_peaks_in_january_and_averages_to_zero():
    from synthetic.generators.uva_padova import cold_from_doy, cold_series

    doy = np.arange(1, 366)
    assert float(cold_from_doy(np.array(15.0))) == pytest.approx(1.0)
    assert abs(float(np.mean(cold_from_doy(doy)))) < 1e-10
    cold = cold_series(datetime(2024, 1, 1), 220)
    july = (datetime(2024, 7, 15).date() - datetime(2024, 1, 1).date()).days
    assert float(cold[14]) == pytest.approx(1.0, abs=1e-6)
    assert float(cold[july]) == pytest.approx(-1.0, abs=0.02)


def test_a_dawn_shift_moves_the_production_peak_with_breakfast():
    from datetime import datetime

    from synthetic.generators.uva_padova import Person, circadian_egp_factor, meal_plan

    assert circadian_egp_factor(7 * 60, 0.4, 60) == pytest.approx(1.4)
    assert circadian_egp_factor(5 * 60, 0.4, -60) == pytest.approx(1.4)
    person = Person(
        base_name="adult#001", loop=False, basal_factor=1.0, carb_count_sigma=0.0,
        miss_bolus_prob=0.0, bolus_delay=0.0, meal_scale=1.0, snack_prob=0.0,
        correction_threshold=250.0, target=120.0,
    )
    tuning = Tuning(meal_size_sigma=0.0, season_dawn_minutes=60.0, season_meal=0.5)
    january = meal_plan(np.random.default_rng(6), person, tuning, 1, start=datetime(2024, 1, 15))
    july = meal_plan(np.random.default_rng(6), person, tuning, 1, start=datetime(2024, 7, 15))

    def breakfast(plan: dict[int, float]) -> int:
        morning = [minute for minute, grams in plan.items() if minute < 12 * 60 and grams >= 20]
        assert morning
        return min(morning)

    def dinner(plan: dict[int, float]) -> float:
        evening = [grams for minute, grams in plan.items() if minute >= 16 * 60]
        assert evening
        return max(evening)

    assert breakfast(january) - breakfast(july) > 90
    assert dinner(january) > dinner(july) * 2


def test_illness_follows_the_cold_and_a_zero_amplitude_keeps_the_old_draw():
    from datetime import datetime

    from synthetic.generators.uva_padova import cold_series, illness_mask

    plain = Tuning(illness_per_30d=1.5, illness_days=[2.0, 2.0])
    cold = cold_series(datetime(2024, 1, 1), 400)
    same = illness_mask(np.random.default_rng(4), 400, plain, cold)
    baseline = illness_mask(np.random.default_rng(4), 400, plain)
    assert np.array_equal(same, baseline)
    seasonal = Tuning(illness_per_30d=2.0, illness_days=[2.0, 2.0], season_illness=0.8)
    mask = illness_mask(np.random.default_rng(4), 400, seasonal, cold)
    winter = mask[cold > 0.5].mean()
    summer = mask[cold < -0.5].mean()
    assert winter > summer * 2


def test_a_warm_site_fades_and_a_cold_site_is_slower():
    from datetime import datetime

    from synthetic.generators.uva_padova import apply_site_climate, cold_series

    cold = cold_series(datetime(2024, 1, 1), 220)
    july = (datetime(2024, 7, 15).date() - datetime(2024, 1, 1).date()).days
    flat = apply_site_climate(np.ones(220), cold, Tuning(season_site=0.08))
    assert float(flat[14]) == pytest.approx(0.92, abs=0.01)
    assert float(flat[july]) == pytest.approx(1.08, abs=0.02)
    raw = np.array([1.0, 1.0, 1.0, 1.0, 1.05, 1.05, 1.05, 1.05])
    block_cold = np.array([0.9, 0.9, 0.9, 0.9, -0.9, -0.9, -0.9, -0.9])
    faded = apply_site_climate(raw, block_cold, Tuning(season_site=0.1))
    assert float(faded[4]) > float(faded[7])
    climate = 1.0 - 0.1 * block_cold
    assert float(faded[4:8].mean()) == pytest.approx(float((raw[4:8] * climate[4:8]).mean()), abs=1e-6)


def test_outdoor_exercise_is_rarer_in_the_cold_and_leaves_winter_weekends_alone():
    from datetime import datetime

    from synthetic.generators.uva_padova import _BOUT, cold_series, exercise_activity

    tuning = Tuning(
        exercise_per_week=[7.0, 7.0],
        exercise_minutes=[60.0, 60.0],
        exercise_hour=[16.0, 16.0],
        exercise_hour_sd=0.0,
        exercise_after_hours=1.0,
        season_exercise=0.9,
        season_exercise_clock=45.0,
        season_outdoor_fraction=1.0,
        season_weekend_bout=True,
        weekend_days=[5, 6],
    )
    cold = cold_series(datetime(2024, 1, 1), 220)
    activity = exercise_activity(np.random.default_rng(8), 220 * 24 * 60, tuning, cold, start_weekday=0)
    assert activity is not None
    on = activity == _BOUT
    starts = np.zeros(len(on), dtype=bool)
    starts[0] = bool(on[0])
    starts[1:] = on[1:] & ~on[:-1]
    minutes = np.flatnonzero(starts)
    days = minutes // (24 * 60)
    clock = (minutes % (24 * 60)) / 60.0
    january = days < 31
    july_start = (datetime(2024, 7, 1).date() - datetime(2024, 1, 1).date()).days
    july = (days >= july_start) & (days < july_start + 31)
    assert int(july.sum()) > int(january.sum()) * 3
    winter_weekend = int((((days % 7) >= 5) & january).sum())
    summer_weekend = int((((days % 7) >= 5) & july).sum())
    assert winter_weekend == 0
    assert summer_weekend > 0
    assert float(np.median(clock[july])) < float(np.median(clock[january]))


def test_v5_leaves_the_climate_off_and_v6_turns_it_on_without_a_target_sine():
    root = Path(__file__).resolve().parents[1] / "docs" / "synthetic"
    v5 = Tuning.from_json(root / "generator_config_v5.json")
    assert v5.season_illness == 0.0
    assert v5.season_exercise == 0.0
    assert v5.season_weekend_bout is False
    v6 = Tuning.from_json(root / "generator_config_v6.json")
    assert v6.season_amplitude == 0.0
    assert v6.season_illness == 0.5
    assert v6.season_meal == 0.08
    assert v6.season_fsnc == 0.03
    assert v6.season_dawn_minutes == 60.0
    assert v6.season_dawn_gain == 0.15
    assert v6.season_exercise == 0.4
    assert v6.season_exercise_clock == 45.0
    assert v6.season_outdoor_fraction == 0.5
    assert v6.season_weekend_bout is True
    assert v6.season_site == 0.08
    assert v6.season_miss == 0.1
    assert v6.season_dropout == 0.0


def test_the_climate_keeps_the_sensor_inside_its_range_and_pins_to_january():
    knobs = {
        "loop_fraction": 1.0,
        "dropouts_per_day": 0.0,
        "season_illness": 0.5,
        "season_meal": 0.08,
        "season_fsnc": 0.03,
        "season_dawn_minutes": 60.0,
        "season_dawn_gain": 0.15,
        "season_exercise": 0.4,
        "season_exercise_clock": 45.0,
        "season_outdoor_fraction": 1.0,
        "season_weekend_bout": True,
        "season_site": 0.08,
        "season_miss": 0.1,
        "illness_per_30d": 1.3,
        "exercise_per_week": [2.0, 4.0],
        "egp_circadian": 0.45,
        "site_ka_log_sd": 0.12,
    }
    frame, person = _simulate_task((0, 9, 4, {**Tuning().to_json(), **knobs}, START, 0))
    finite = frame.filter(pl.col("CGM").is_not_nan())
    assert finite.height > 200
    assert bool(finite["CGM"].is_between(40.0, 400.0).all())
    assert person["start"] == "2024-01-01"
    assert len(person["illness_day"]) == 4
    assert len(person["bout_day"]) == 4

