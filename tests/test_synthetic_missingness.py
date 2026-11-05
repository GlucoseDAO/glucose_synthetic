"""Holes copied from real people onto a complete simulated grid."""
from __future__ import annotations

import json
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from synthetic.missingness import (
    DAY_STEPS,
    assign_donors,
    event_keep_rate,
    glucose_holes,
    mask_frame,
    measure_profile,
    person_key,
    write_masked,
)


def _grid(start: datetime, steps: int, drop: range | None = None) -> list[datetime]:
    skipped = set(drop or range(0))
    return [start + timedelta(minutes=5 * t) for t in range(steps) if t not in skipped]


def _person(
    source: str,
    ident: str,
    dates: list[datetime],
    *,
    carbs_at: set[int] | None = None,
    bolus_at: set[int] | None = None,
    basal_null_at: set[int] | None = None,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for i, date in enumerate(dates):
        rows.append({
            "source_file": source,
            "id": ident,
            "date": date,
            "CGM": 120.0,
            "basal": None if basal_null_at and i in basal_null_at else 0.05,
            "bolus": 2.0 if bolus_at and i in bolus_at else 0.0,
            "carbs": 40.0 if carbs_at and i in carbs_at else 0.0,
        })
    return rows


def test_event_keep_rate_drops_only_the_surplus() -> None:
    assert event_keep_rate(3.0, 6.0, False) == 0.5
    assert event_keep_rate(6.0, 3.0, False) == 1.0
    assert event_keep_rate(3.0, 6.0, True) == 0.0
    assert event_keep_rate(0.0, 4.0, False) == 0.0
    assert event_keep_rate(2.0, 0.0, False) == 1.0


def test_measured_holes_match_the_grid() -> None:
    start = datetime(2024, 1, 1)
    silent = _person("study", "silent", _grid(start, DAY_STEPS, drop=range(100, 112)))
    logging = _person(
        "study", "logging", _grid(start, DAY_STEPS),
        carbs_at={10, 20, 30}, bolus_at={40, 50}, basal_null_at=set(range(72)),
    )
    profile = measure_profile(pl.DataFrame(silent + logging).lazy())
    by_key = {donor.key: donor for donor in profile.donors}
    quiet = by_key[person_key("study", "silent")]
    loud = by_key[person_key("study", "logging")]
    assert quiet.never_carbs and quiet.never_bolus
    assert quiet.glucose_missing_share == 12 / DAY_STEPS
    assert quiet.basal_missing_share == 0.0
    assert loud.carb_rows_per_day == 3.0
    assert loud.bolus_rows_per_day == 2.0
    assert loud.basal_missing_share == 72 / DAY_STEPS
    assert loud.glucose_missing_share == 0.0
    assert profile.gap_lengths == (12,)
    assert profile.gap_weights == (1,)
    assert profile.row_weighted_flag("never_carbs") == quiet.rows / profile.real_rows


def test_glucose_holes_leave_a_reading_and_repeat() -> None:
    lengths = np.array([4], dtype=np.int64)
    weights = np.array([1.0])
    first = glucose_holes(400, 0.4, lengths, weights, np.random.default_rng(7))
    second = glucose_holes(400, 0.4, lengths, weights, np.random.default_rng(7))
    assert first.tolist() == second.tolist()
    assert 0 < int(first.sum()) < 400


def test_a_person_who_never_logs_loses_every_meal_and_bolus() -> None:
    start = datetime(2024, 1, 1)
    real = _person("study", "silent", _grid(start, DAY_STEPS))
    profile = measure_profile(pl.DataFrame(real).lazy())
    donor = profile.donors[0]
    sim = pl.DataFrame(_person(
        "SIM-simglucose", "s0", _grid(start, 48),
        carbs_at={10, 11, 12, 30}, bolus_at={5, 6},
    ))
    key = person_key("SIM-simglucose", "s0")
    masked, counts = mask_frame(
        sim, {key: donor.key}, {donor.key: donor},
        np.array(profile.gap_lengths, dtype=np.int64),
        np.array(profile.gap_weights, dtype=np.float64),
        seed=42,
    )
    assert counts["people_without_carbs"] == 1
    assert counts["people_without_bolus"] == 1
    assert masked.get_column("carbs").drop_nulls().gt(0).sum() == 0
    assert masked.get_column("bolus").drop_nulls().gt(0).sum() == 0
    assert masked.height == 48


def test_assignment_is_stable_and_the_parquet_round_trip_writes(tmp_path) -> None:
    start = datetime(2024, 1, 1)
    real_rows = _person("study", "silent", _grid(start, 36, drop=range(10, 16)))
    real_rows += _person(
        "study", "logging", _grid(start, 36), carbs_at={4, 5}, bolus_at={8},
    )
    sim_rows = _person("SIM-simglucose", "s0", _grid(start, 36), carbs_at={3, 4, 20})
    sim_rows += _person("SIM-simglucose", "s1", _grid(start, 36), carbs_at={7}, bolus_at={9})
    real = tmp_path / "real.parquet"
    sim = tmp_path / "sim.parquet"
    pl.DataFrame(real_rows).write_parquet(real)
    pl.DataFrame(sim_rows).write_parquet(sim)
    profile = measure_profile(pl.scan_parquet(real))
    keys = [person_key("SIM-simglucose", "s0"), person_key("SIM-simglucose", "s1")]
    assert assign_donors(keys, profile, 42) == assign_donors(list(reversed(keys)), profile, 42)
    out = tmp_path / "masked.parquet"
    payload = write_masked(real, sim, out, tmp_path / "profile.json", seed=42, batch_people=1)
    written = json.loads((tmp_path / "profile.json").read_text())
    assert written["donors"] == 2
    assert written["applied"]["people"] == 2
    assert payload["applied"]["rows"] == 72
    masked = pl.read_parquet(out)
    assert masked.height == 72
    assert set(masked.columns) >= {"CGM", "basal", "bolus", "carbs", "source_file", "id", "date"}
