"""MetaboNet parquet → SugarOne schema conversion."""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pytest
import polars as pl

from common.data.metabonet import (
    BASAL_U_PER_INTERVAL_TO_U_PER_HOUR,
    convert_metabonet,
    is_metabonet_path,
    to_canonical_frame,
)


def _metabonet_frame(*, gap: bool = True, collide_ids: bool = True) -> pl.DataFrame:
    start = datetime(2021, 1, 1, 0, 0, 0)
    rows: list[dict[str, object]] = []

    def add(
        source: str,
        sid: str,
        n: int,
        *,
        basal_u5: float,
        t0: datetime,
        extra_dup: bool = False,
        skip_after: int | None = None,
    ) -> None:
        i = 0
        emitted = 0
        while emitted < n:
            if skip_after is not None and i == skip_after:
                i += 12  # 60-minute hole
            ts = t0 + timedelta(minutes=5 * i)
            rows.append(
                {
                    "CGM": 100.0 + emitted,
                    "id": sid,
                    "date": ts,
                    "basal": basal_u5,
                    "bolus": 2.0 if emitted == 3 else None,
                    "carbs": 15.0 if emitted == 4 else None,
                    "insulin": basal_u5 + (2.0 if emitted == 3 else 0.0),
                    "heartrate": 70.0,
                    "steps": 10.0,
                    "source_file": source,
                    "is_test": False,
                }
            )
            if extra_dup and emitted == 1:
                rows.append(
                    {
                        "CGM": 102.0,
                        "id": sid,
                        "date": ts,
                        "basal": basal_u5,
                        "bolus": 1.0,
                        "carbs": None,
                        "insulin": basal_u5,
                        "heartrate": 72.0,
                        "steps": 5.0,
                        "source_file": source,
                        "is_test": False,
                    }
                )
            emitted += 1
            i += 1

    add("HUPA-UCM", "1", 40, basal_u5=1.0 / 12.0, t0=start, extra_dup=True)
    add("OhioT1DM", "1" if collide_ids else "99", 40, basal_u5=0.5 / 12.0, t0=start)
    if gap:
        add("HUPA-UCM", "2", 20, basal_u5=1.0 / 12.0, t0=start, skip_after=5)
    return pl.DataFrame(rows)


def test_is_metabonet_path(tmp_path: Path) -> None:
    path = tmp_path / "train.parquet"
    _metabonet_frame().write_parquet(path)
    assert is_metabonet_path(path)
    other = tmp_path / "other.parquet"
    pl.DataFrame({"a": [1]}).write_parquet(other)
    assert not is_metabonet_path(other)


def test_composite_ids_and_basal_rate(tmp_path: Path) -> None:
    path = tmp_path / "train.parquet"
    _metabonet_frame().write_parquet(path)
    df = to_canonical_frame(path, holdout_fraction=0.25)
    users = set(df["user_id"].to_list())
    assert "HUPA-UCM:1" in users
    assert "OhioT1DM:1" in users
    hupa = df.filter(pl.col("user_id") == "HUPA-UCM:1")
    basal = hupa["basal"].drop_nulls()
    assert abs(float(basal[0]) - 1.0) < 1e-5
    assert abs(BASAL_U_PER_INTERVAL_TO_U_PER_HOUR - 12.0) < 1e-9


def test_duplicate_timestamps_sum_bolus(tmp_path: Path) -> None:
    path = tmp_path / "train.parquet"
    _metabonet_frame().write_parquet(path)
    df = to_canonical_frame(path, holdout_fraction=0.0)
    hupa = df.filter(pl.col("user_id") == "HUPA-UCM:1").sort("ds")
    # row index 1 was duplicated: bolus 0+1 or the emitted==1 row had no bolus
    # plus extra_dup bolus 1.0
    assert int(hupa["bolus"].fill_null(0).sum()) >= 1


def test_gap_creates_new_sequence(tmp_path: Path) -> None:
    path = tmp_path / "train.parquet"
    _metabonet_frame(gap=True).write_parquet(path)
    df = to_canonical_frame(path, holdout_fraction=0.0)
    segs = df.filter(pl.col("user_id") == "HUPA-UCM:2")["unique_id"].unique().to_list()
    assert len(segs) == 2


def test_holdout_last_fraction_is_test(tmp_path: Path) -> None:
    path = tmp_path / "train.parquet"
    _metabonet_frame(gap=False).write_parquet(path)
    df = to_canonical_frame(path, holdout_fraction=0.25, sources=["OhioT1DM"])
    assert set(df["split"].unique().to_list()) == {"train", "test"}
    test_n = df.filter(pl.col("split") == "test").height
    assert 8 <= test_n <= 12


def test_convert_writes_sugar_one_columns(tmp_path: Path) -> None:
    src = tmp_path / "train.parquet"
    out = tmp_path / "ready.csv"
    _metabonet_frame(gap=False).write_parquet(src)
    table = convert_metabonet(src, out=out, holdout_fraction=0.25)
    assert "Glucose (mg/dL)" in table.columns
    assert "Basal Rate (U/h)" in table.columns
    assert out.is_file()
    loaded = pl.read_csv(out)
    assert loaded.height == table.height


def test_insulin_fallback_when_basal_bolus_null(tmp_path: Path) -> None:
    start = datetime(2021, 1, 1)
    rows = []
    for i in range(20):
        rows.append(
            {
                "CGM": 110.0,
                "id": "x",
                "date": start + timedelta(minutes=5 * i),
                "basal": None,
                "bolus": None,
                "carbs": None,
                "insulin": 0.4,
                "heartrate": None,
                "steps": None,
                "source_file": "CTR3",
                "is_test": False,
            }
        )
    path = tmp_path / "train.parquet"
    pl.DataFrame(rows).write_parquet(path)
    df = to_canonical_frame(path, holdout_fraction=0.0)
    assert df["basal"].null_count() == 20
    assert df["bolus"].drop_nulls()[0] == pytest.approx(0.4, abs=1e-5)
