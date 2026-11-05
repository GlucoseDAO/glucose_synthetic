#!/usr/bin/env python3
"""``manifest_v1``: the frozen subject/partition contract for MetaboNet.

Every trainer resolved its own split from ``--fraction`` / ``--holdout`` /
``--val-fraction`` / ``--seed``, so "train model X" meant something different
each time and two rows on the leaderboard were not necessarily comparable. A
worse failure hid inside that: subject sampling drew from an unordered
``.unique()``, so even an identical command with an identical seed selected
different people.

This module builds the split once, writes it with a content hash, and hands
every trainer the same answer. Per EXECUTION_PLAN.md §3.3:

- the split RNG is fixed *independently* of the training RNG, so changing an
  optimization seed can never move a person between partitions;
- subjects are assigned before filling, scaler fitting or window generation;
- new-person partitions are disjoint whole subjects, stratified by cohort;
- known-person partitions are chronological cuts inside each fit subject.

Partition roles (§3.3):

============== =========================================================
``fit``        First 70% of each fit subject's record. Training, scalers.
``tune_known`` Next 15% of those records. Known-person development.
``confirm_known`` Last 15%. One pass after candidate freeze.
``tune_new``   Whole subjects held out of fit. New-person development.
``confirm_new`` Disjoint whole subjects. One pass after freeze.
============== =========================================================
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

SCHEMA_VERSION: str = "manifest_v1"

# Fixed and unrelated to any training seed. Changing this reshuffles people
# between partitions and invalidates every recorded comparison, so it is a
# constant rather than a flag.
SPLIT_SEED: int = 20260913

DEFAULT_TUNE_NEW_FRACTION: float = 0.12
DEFAULT_CONFIRM_NEW_FRACTION: float = 0.10
DEFAULT_FIT_FRACTION: float = 0.70
DEFAULT_TUNE_KNOWN_FRACTION: float = 0.15

ROLE_FIT: str = "fit"
ROLE_TUNE_KNOWN: str = "tune_known"
ROLE_CONFIRM_KNOWN: str = "confirm_known"
ROLE_TUNE_NEW: str = "tune_new"
ROLE_CONFIRM_NEW: str = "confirm_new"

SUBJECT_ROLES: tuple[str, ...] = (ROLE_FIT, ROLE_TUNE_NEW, ROLE_CONFIRM_NEW)

# Tracked in git, unlike everything under data/: the split contract is
# provenance for every leaderboard row, so it has to travel with the repo.
DEFAULT_MANIFEST_PATH: str = "docs/metabonet/results/manifest_v1.json"


def subject_frame(train_path: Path) -> pl.DataFrame:
    """One row per subject: id, cohort, row count, first/last timestamp.

    Read from the raw parquet before any imputation, so the partition never
    depends on fill behaviour that a later change might alter.
    """
    return (
        pl.scan_parquet(train_path)
        .select(
            (
                pl.col("source_file").fill_null("unknown")
                + pl.lit(":")
                + pl.col("id").cast(pl.Utf8)
            ).alias("subject_id"),
            pl.col("source_file").fill_null("unknown").alias("cohort"),
            pl.col("date"),
        )
        .group_by("subject_id", "cohort")
        .agg(
            pl.len().alias("n_rows"),
            pl.col("date").min().alias("ts_min"),
            pl.col("date").max().alias("ts_max"),
        )
        .sort("subject_id")
        .collect(engine="streaming")
    )


def _allocate_cohort(
    n: int, tune_new_fraction: float, confirm_new_fraction: float
) -> tuple[int, int]:
    """New-person counts for one cohort.

    A cohort too small to give up whole people keeps them all in ``fit``:
    §3.3 forbids applying a minimum mechanically to small cohorts, and a
    one-subject development partition measures nothing anyway.
    """
    if n < 3:
        return 0, 0
    n_tune = int(np.floor(n * tune_new_fraction))
    n_confirm = int(np.floor(n * confirm_new_fraction))
    # Never strip a cohort of its fit subjects.
    while n_tune + n_confirm > n - 1 and (n_tune > 0 or n_confirm > 0):
        if n_confirm >= n_tune:
            n_confirm -= 1
        else:
            n_tune -= 1
    return n_tune, n_confirm


def build_manifest(
    train_path: Path,
    *,
    tune_new_fraction: float = DEFAULT_TUNE_NEW_FRACTION,
    confirm_new_fraction: float = DEFAULT_CONFIRM_NEW_FRACTION,
    fit_fraction: float = DEFAULT_FIT_FRACTION,
    tune_known_fraction: float = DEFAULT_TUNE_KNOWN_FRACTION,
    split_seed: int = SPLIT_SEED,
) -> dict[str, Any]:
    """Assign every subject a role and pin each fit subject's time cuts."""
    if not 0.0 < fit_fraction < 1.0:
        raise ValueError(f"fit_fraction must be in (0, 1), got {fit_fraction}")
    if not 0.0 < tune_known_fraction < 1.0:
        raise ValueError(
            f"tune_known_fraction must be in (0, 1), got {tune_known_fraction}"
        )
    if fit_fraction + tune_known_fraction >= 1.0:
        raise ValueError(
            "fit_fraction + tune_known_fraction must leave room for "
            f"confirm_known, got {fit_fraction} + {tune_known_fraction}"
        )

    subjects = subject_frame(train_path)
    if subjects.is_empty():
        raise ValueError(f"No subjects in {train_path}")

    rng = np.random.default_rng(split_seed)
    roles: dict[str, str] = {}
    cohort_counts: dict[str, dict[str, int]] = {}

    for cohort in sorted(subjects["cohort"].unique().to_list()):
        ids = (
            subjects.filter(pl.col("cohort") == cohort)
            .sort("subject_id")["subject_id"]
            .to_list()
        )
        n_tune, n_confirm = _allocate_cohort(
            len(ids), tune_new_fraction, confirm_new_fraction
        )
        # Permute a sorted list: the order in is fixed, so the order out
        # depends only on split_seed.
        order = rng.permutation(len(ids))
        picked = [ids[i] for i in order]
        for sid in picked[:n_tune]:
            roles[sid] = ROLE_TUNE_NEW
        for sid in picked[n_tune : n_tune + n_confirm]:
            roles[sid] = ROLE_CONFIRM_NEW
        for sid in picked[n_tune + n_confirm :]:
            roles[sid] = ROLE_FIT
        cohort_counts[cohort] = {
            "subjects": len(ids),
            ROLE_TUNE_NEW: n_tune,
            ROLE_CONFIRM_NEW: n_confirm,
            ROLE_FIT: len(ids) - n_tune - n_confirm,
        }

    entries: list[dict[str, Any]] = []
    for row in subjects.iter_rows(named=True):
        sid = row["subject_id"]
        entry: dict[str, Any] = {
            "subject_id": sid,
            "cohort": row["cohort"],
            "role": roles[sid],
            "n_rows": int(row["n_rows"]),
            "ts_min": _iso(row["ts_min"]),
            "ts_max": _iso(row["ts_max"]),
        }
        entries.append(entry)
    entries.sort(key=lambda e: e["subject_id"])

    manifest: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "source": str(train_path),
        "split_seed": int(split_seed),
        "fractions": {
            "tune_new": tune_new_fraction,
            "confirm_new": confirm_new_fraction,
            "fit": fit_fraction,
            "tune_known": tune_known_fraction,
        },
        "totals": {
            "subjects": len(entries),
            **{
                role: sum(1 for e in entries if e["role"] == role)
                for role in SUBJECT_ROLES
            },
        },
        "cohorts": cohort_counts,
        "subjects": entries,
    }
    manifest["content_hash"] = compute_hash(manifest)
    return manifest


def _iso(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def compute_hash(manifest: Mapping[str, Any]) -> str:
    """Hash the assignment, not the surrounding bookkeeping.

    Only the fields that decide which rows a model may train on take part, so
    a rebuild that changes nothing meaningful still matches a recorded run.
    """
    payload = {
        "schema": manifest["schema"],
        "split_seed": manifest["split_seed"],
        "fractions": manifest["fractions"],
        "subjects": [
            {"subject_id": e["subject_id"], "role": e["role"]}
            for e in manifest["subjects"]
        ],
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def write_manifest(manifest: Mapping[str, Any], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=False))
    return path


def load_manifest(path: Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"No manifest at {path}. Build it with "
            f"`glucose metabonet manifest build`."
        )
    manifest = json.loads(path.read_text())
    if manifest.get("schema") != SCHEMA_VERSION:
        raise ValueError(
            f"{path} is schema {manifest.get('schema')!r}, expected "
            f"{SCHEMA_VERSION!r}"
        )
    recorded = manifest.get("content_hash")
    actual = compute_hash(manifest)
    if recorded != actual:
        raise ValueError(
            f"{path} content_hash {recorded!r} does not match its own "
            f"assignment ({actual!r}); the file has been edited by hand."
        )
    return manifest


def roles_by_subject(manifest: Mapping[str, Any]) -> dict[str, str]:
    return {e["subject_id"]: e["role"] for e in manifest["subjects"]}


def subjects_with_role(manifest: Mapping[str, Any], role: str) -> list[str]:
    return sorted(e["subject_id"] for e in manifest["subjects"] if e["role"] == role)


def apply_manifest(
    frame: pl.DataFrame,
    manifest: Mapping[str, Any],
    *,
    unique_id_column: str = "unique_id",
    subject_column: str | None = None,
) -> pl.DataFrame:
    """Stamp a ``split`` column of manifest roles onto a canonical frame.

    ``fit`` subjects are cut chronologically inside each subject; whole-subject
    roles keep every row. Rows whose subject is absent from the manifest are
    dropped -- an unknown subject is a data mismatch, not a training row.
    """
    fractions = manifest["fractions"]
    fit_frac = float(fractions["fit"])
    tune_known_frac = float(fractions["tune_known"])

    subject_col = subject_column or unique_id_column
    role_map = roles_by_subject(manifest)

    # A map expression, not a join. Attaching a per-subject label to every row by
    # joining a ~1.7k-row table against a ~100M-row frame materialises a second
    # copy of the frame: measured at 345 subjects, this single call took peak RSS
    # from 7.5 GB to 14.1 GB for a 1.3 GB input. `replace_strict` does it in
    # place against a small hash. `default=None` plus the filter reproduces the
    # inner join's semantics exactly -- a subject absent from the manifest is a
    # data mismatch and its rows are dropped, not kept with a null role.
    frame = frame.with_columns(
        pl.col(subject_col).cast(pl.Utf8).alias("_subject")
    ).with_columns(
        pl.col("_subject").replace_strict(role_map, default=None).alias("_role")
    ).filter(pl.col("_role").is_not_null())

    fit_rows = frame.filter(pl.col("_role") == ROLE_FIT)
    other_rows = frame.filter(pl.col("_role") != ROLE_FIT)

    if not fit_rows.is_empty():
        # Window aggregation rather than group_by + join, for the same reason as
        # above: the cut timestamps are per-subject scalars broadcast back onto
        # every row, which is what `over` does without a second materialisation.
        fit_rows = (
            fit_rows.with_columns(
                pl.col("ds").quantile(fit_frac).over("_subject").alias("_cut_fit"),
                pl.col("ds")
                .quantile(fit_frac + tune_known_frac)
                .over("_subject")
                .alias("_cut_tune"),
            )
            .with_columns(
                pl.when(pl.col("ds") < pl.col("_cut_fit"))
                .then(pl.lit(ROLE_FIT))
                .when(pl.col("ds") < pl.col("_cut_tune"))
                .then(pl.lit(ROLE_TUNE_KNOWN))
                .otherwise(pl.lit(ROLE_CONFIRM_KNOWN))
                .alias("_role")
            )
            .drop("_cut_fit", "_cut_tune")
        )

    out = pl.concat([fit_rows, other_rows], how="vertical")
    return out.with_columns(pl.col("_role").alias("split")).drop("_subject", "_role")


def manifest_splits(
    frame: pl.DataFrame,
    manifest: Mapping[str, Any],
    *,
    unique_id_column: str = "unique_id",
    subject_column: str | None = None,
    include_confirm: bool = False,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Manifest roles → the ``(train, val, test)`` triple trainers expect.

    ``val`` pools ``tune_known`` and ``tune_new``: development ranks over their
    fixed union (§3.3). ``test`` is the confirmation pool and stays **empty**
    unless ``include_confirm`` is set, because confirmation is spent once after
    a candidate freeze -- handing it to every training run is how a holdout
    quietly becomes a validation set.
    """
    stamped = apply_manifest(
        frame,
        manifest,
        unique_id_column=unique_id_column,
        subject_column=subject_column,
    )
    train = stamped.filter(pl.col("split") == ROLE_FIT)
    val = stamped.filter(pl.col("split").is_in([ROLE_TUNE_KNOWN, ROLE_TUNE_NEW]))
    if include_confirm:
        test = stamped.filter(
            pl.col("split").is_in([ROLE_CONFIRM_KNOWN, ROLE_CONFIRM_NEW])
        )
    else:
        test = stamped.clear()
    return train, val, test


def summarize(manifest: Mapping[str, Any]) -> str:
    totals = manifest["totals"]
    lines = [
        f"{manifest['schema']}  hash={manifest['content_hash']}  "
        f"split_seed={manifest['split_seed']}",
        f"source: {manifest['source']}",
        f"subjects: {totals['subjects']:,}",
    ]
    for role in SUBJECT_ROLES:
        lines.append(f"  {role:<13} {totals.get(role, 0):,}")
    lines.append("cohorts:")
    for cohort, counts in sorted(manifest["cohorts"].items()):
        lines.append(
            f"  {cohort:<28} n={counts['subjects']:<6,} "
            f"fit={counts[ROLE_FIT]:<6,} "
            f"tune_new={counts[ROLE_TUNE_NEW]:<5,} "
            f"confirm_new={counts[ROLE_CONFIRM_NEW]:,}"
        )
    return "\n".join(lines)


def resolve_manifest_path(path: str | Path | None) -> Path:
    return Path(path) if path else Path(DEFAULT_MANIFEST_PATH)


__all__ = [
    "SCHEMA_VERSION",
    "SPLIT_SEED",
    "DEFAULT_MANIFEST_PATH",
    "ROLE_FIT",
    "ROLE_TUNE_KNOWN",
    "ROLE_CONFIRM_KNOWN",
    "ROLE_TUNE_NEW",
    "ROLE_CONFIRM_NEW",
    "SUBJECT_ROLES",
    "build_manifest",
    "write_manifest",
    "load_manifest",
    "compute_hash",
    "roles_by_subject",
    "subjects_with_role",
    "apply_manifest",
    "manifest_splits",
    "summarize",
    "resolve_manifest_path",
]
