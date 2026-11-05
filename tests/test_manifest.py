"""manifest_v1: determinism, disjointness, hash integrity, split mapping."""
from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl
import pytest

from common.manifest import (
    ROLE_CONFIRM_KNOWN,
    ROLE_CONFIRM_NEW,
    ROLE_FIT,
    ROLE_TUNE_KNOWN,
    ROLE_TUNE_NEW,
    apply_manifest,
    build_manifest,
    compute_hash,
    load_manifest,
    manifest_splits,
    roles_by_subject,
    subjects_with_role,
    write_manifest,
)


def _parquet(tmp_path, n_subjects: int = 40, n_rows: int = 60, cohorts: int = 2):
    rows = []
    base = datetime(2026, 1, 1)
    for s in range(n_subjects):
        cohort = f"study_{s % cohorts}"
        for t in range(n_rows):
            rows.append(
                {
                    "source_file": cohort,
                    "id": f"subj{s:03d}",
                    "date": base + timedelta(minutes=5 * t),
                    "CGM": 100.0 + t,
                }
            )
    path = tmp_path / "train.parquet"
    pl.DataFrame(rows).write_parquet(path)
    return path


def _canonical(path):
    return (
        pl.read_parquet(path)
        .select(
            (pl.col("source_file") + pl.lit(":") + pl.col("id")).alias("unique_id"),
            pl.col("date").alias("ds"),
            pl.col("CGM").alias("glucose"),
        )
    )


def test_build_is_deterministic(tmp_path):
    p = _parquet(tmp_path)
    a = build_manifest(p)
    b = build_manifest(p)
    assert a["content_hash"] == b["content_hash"]
    assert roles_by_subject(a) == roles_by_subject(b)


def test_roles_are_disjoint_and_total(tmp_path):
    m = build_manifest(_parquet(tmp_path))
    fit = set(subjects_with_role(m, ROLE_FIT))
    tune = set(subjects_with_role(m, ROLE_TUNE_NEW))
    conf = set(subjects_with_role(m, ROLE_CONFIRM_NEW))
    assert fit & tune == set()
    assert fit & conf == set()
    assert tune & conf == set()
    assert len(fit | tune | conf) == m["totals"]["subjects"]


def test_every_cohort_keeps_fit_subjects(tmp_path):
    m = build_manifest(_parquet(tmp_path, n_subjects=40, cohorts=4))
    for cohort, counts in m["cohorts"].items():
        assert counts[ROLE_FIT] >= 1, cohort


def test_tiny_cohort_keeps_everyone_in_fit(tmp_path):
    m = build_manifest(_parquet(tmp_path, n_subjects=2, cohorts=1))
    assert m["totals"][ROLE_TUNE_NEW] == 0
    assert m["totals"][ROLE_CONFIRM_NEW] == 0
    assert m["totals"][ROLE_FIT] == 2


def test_split_seed_is_independent_of_training_seed(tmp_path):
    """A different split_seed must move people; nothing else may."""
    p = _parquet(tmp_path)
    a = build_manifest(p, split_seed=1)
    b = build_manifest(p, split_seed=2)
    assert a["content_hash"] != b["content_hash"]


def test_hash_detects_hand_edit(tmp_path):
    p = _parquet(tmp_path)
    m = build_manifest(p)
    m["subjects"][0]["role"] = (
        ROLE_TUNE_NEW if m["subjects"][0]["role"] != ROLE_TUNE_NEW else ROLE_FIT
    )
    out = write_manifest(m, tmp_path / "m.json")
    with pytest.raises(ValueError, match="does not match"):
        load_manifest(out)


def test_roundtrip(tmp_path):
    p = _parquet(tmp_path)
    m = build_manifest(p)
    out = write_manifest(m, tmp_path / "m.json")
    assert load_manifest(out)["content_hash"] == m["content_hash"]


def test_apply_manifest_cuts_fit_subjects_chronologically(tmp_path):
    p = _parquet(tmp_path)
    m = build_manifest(p)
    stamped = apply_manifest(_canonical(p), m)
    fit_subject = subjects_with_role(m, ROLE_FIT)[0]
    rows = stamped.filter(pl.col("unique_id") == fit_subject).sort("ds")
    roles = rows["split"].to_list()
    assert set(roles) <= {ROLE_FIT, ROLE_TUNE_KNOWN, ROLE_CONFIRM_KNOWN}
    # chronological: fit then tune_known then confirm_known, never interleaved
    order = {ROLE_FIT: 0, ROLE_TUNE_KNOWN: 1, ROLE_CONFIRM_KNOWN: 2}
    ranks = [order[r] for r in roles]
    assert ranks == sorted(ranks)


def test_new_person_subjects_keep_every_row(tmp_path):
    p = _parquet(tmp_path)
    m = build_manifest(p)
    tune_new = subjects_with_role(m, ROLE_TUNE_NEW)
    if not tune_new:
        pytest.skip("no tune_new subjects in fixture")
    stamped = apply_manifest(_canonical(p), m)
    rows = stamped.filter(pl.col("unique_id") == tune_new[0])
    assert set(rows["split"].to_list()) == {ROLE_TUNE_NEW}


def test_confirmation_is_withheld_by_default(tmp_path):
    p = _parquet(tmp_path)
    m = build_manifest(p)
    train, val, test = manifest_splits(_canonical(p), m)
    assert test.is_empty(), "confirmation must not reach a training run"
    assert not train.is_empty()
    assert not val.is_empty()


def test_confirmation_available_on_request(tmp_path):
    p = _parquet(tmp_path)
    m = build_manifest(p)
    _, _, test = manifest_splits(_canonical(p), m, include_confirm=True)
    assert not test.is_empty()


def test_train_and_val_never_share_a_row(tmp_path):
    p = _parquet(tmp_path)
    m = build_manifest(p)
    train, val, _ = manifest_splits(_canonical(p), m)
    tr = set(zip(train["unique_id"].to_list(), train["ds"].to_list()))
    va = set(zip(val["unique_id"].to_list(), val["ds"].to_list()))
    assert tr & va == set()


def test_unknown_subject_is_dropped(tmp_path):
    p = _parquet(tmp_path)
    m = build_manifest(p)
    frame = _canonical(p)
    stranger = pl.DataFrame(
        {
            "unique_id": ["nowhere:zzz"],
            "ds": [datetime(2026, 1, 1)],
            "glucose": [123.0],
        }
    )
    stamped = apply_manifest(pl.concat([frame, stranger]), m)
    assert "nowhere:zzz" not in stamped["unique_id"].to_list()


def test_hash_ignores_cosmetic_fields(tmp_path):
    p = _parquet(tmp_path)
    m = build_manifest(p)
    before = compute_hash(m)
    m["source"] = "somewhere/else.parquet"
    m["subjects"][0]["n_rows"] = 999999
    assert compute_hash(m) == before
