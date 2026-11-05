"""Shared fixtures for the glucose-forecasting test suite."""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from sugar_one.sugar_one_model import SugarOneModel

TINY_D_MODEL = 8
TINY_N_HEADS = 2
TINY_N_BLOCKS = 1
TINY_FF_UNITS = 16
TINY_INPUT_STEPS = 8
TINY_HORIZON = 2


@pytest.fixture
def tiny_sugar_one_model() -> SugarOneModel:
    return SugarOneModel(
        n_time_steps=TINY_INPUT_STEPS,
        n_features=4,
        d_model=TINY_D_MODEL,
        n_heads=TINY_N_HEADS,
        ff_units=TINY_FF_UNITS,
        n_blocks=TINY_N_BLOCKS,
        prediction_horizon=TINY_HORIZON,
        dropout=0.0,
    )


def _timestamps(n: int, start: datetime | None = None, step_minutes: int = 5) -> list[datetime]:
    base = start or datetime(2020, 1, 1, 0, 0, 0)
    return [base + timedelta(minutes=step_minutes * i) for i in range(n)]


def tiny_sugar_one_df() -> pl.DataFrame:
    """Small canonical-schema DataFrame with glucose/basal/bolus/carbs."""
    rows: list[dict[str, object]] = []

    def add_series(uid: str, split: str, group: str, n: int, glucose0: float, gap_idx: int | None = None):
        ts = _timestamps(n)
        for i in range(n):
            glucose = None if gap_idx is not None and i == gap_idx else glucose0 + i * 0.5
            basal = None if gap_idx is not None and i == gap_idx else 1.0
            rows.append(
                {
                    "unique_id": uid,
                    "ds": ts[i],
                    "glucose": glucose,
                    "basal": basal,
                    "bolus": 2.0 if i % 7 == 0 else None,
                    "carbs": 15.0 if i % 9 == 0 else None,
                    "study_group": group,
                    "split": split,
                    "event_type": "EGV",
                }
            )

    add_series("s-train-a", "train", "T1DM", 20, 100.0, gap_idx=5)
    add_series("s-val-b", "val", "Insulin-T2DM", 15, 110.0)
    add_series("s-test-c", "test", "T1DM", 15, 105.0)
    return pl.DataFrame(rows)


def write_sugar_one_csv(
    path: Path,
    *,
    series: list[tuple[str, str, str, int, float]] | None = None,
) -> None:
    """Write a SugarOne-shape CSV (glucose/basal/bolus/carbs columns)."""
    series = series or [
        ("s-train-a", "train", "T1DM", 40, 100.0),
        ("s-val-b", "val", "Insulin-T2DM", 30, 110.0),
        ("s-test-c", "test", "T1DM", 25, 105.0),
    ]
    rows: list[dict[str, object]] = []
    for uid, split, group, n, glucose0 in series:
        ts = _timestamps(n)
        for i in range(n):
            rows.append(
                {
                    "sequence_id": uid,
                    "Timestamp": ts[i].strftime("%Y-%m-%dT%H:%M:%S"),
                    "Event Type": "EGV",
                    "User ID": uid,
                    "Glucose (mg/dL)": glucose0 + i * 0.5,
                    "Basal Rate (U/h)": "1.0",
                    "Bolus Insulin (U)": "2.0" if i % 7 == 0 else "",
                    "Carbohydrates (g)": "15.0" if i % 9 == 0 else "",
                    "Recommended Split": split,
                    "Study Group": group,
                }
            )
    pl.DataFrame(rows).write_csv(path)


def queue_body(rendered: object) -> str:
    """The QUEUE.md text from `render_queue`, whatever shape it returns.

    `render_queue` returned a string until 376efdd6 gave it a second view and made it return
    `(queue, human_decisions)`. Six test modules read it as text. Where the assertion was
    positive it failed loudly; where it was negative -- `"x" not in rendered` -- a tuple turns
    it into a membership test over two elements and it passes vacuously, so those checks went
    on reporting success while reading nothing.

    One normaliser, so the next element added to that tuple breaks nothing and empties nothing.
    It asserts the result is text rather than returning something a caller would silently
    misread.
    """
    if isinstance(rendered, tuple):
        assert rendered, "render_queue returned an empty tuple"
        rendered = rendered[0]
    assert isinstance(rendered, str), (
        f"render_queue gave {type(rendered).__name__}, not text; an assertion against it would "
        "not read what it claims to read"
    )
    return rendered
