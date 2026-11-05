#!/usr/bin/env python3
"""Convert MetaboNet parquet rows into the project's SugarOne/GluMind CSV schema."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import polars as pl

from common.data.columns import (
    COL_BASAL,
    COL_BOLUS,
    COL_CARB,
    COL_EVENT,
    COL_GLU,
    COL_GLU_VALUE,
    COL_GROUP,
    COL_HR,
    COL_SEQ,
    COL_SPLIT,
    COL_STEPS,
    COL_TS_SHORT,
    COL_USER,
    TS_FORMAT,
)

METABONET_REQUIRED_COLUMNS: tuple[str, ...] = ("CGM", "id", "date")
# Paper stores basal as U delivered in the 5-minute bin, not U/h.
BASAL_INTERVAL_MINUTES: int = 5
BASAL_U_PER_INTERVAL_TO_U_PER_HOUR: float = 60.0 / BASAL_INTERVAL_MINUTES
# Split a person into a new sequence when the grid jumps farther than this.
GAP_SPLIT_MINUTES: int = 15
DEFAULT_HOLDOUT_FRACTION: float = 0.25
DEFAULT_METABONET_PARQUET: Path = Path("data") / "input" / "metabonet" / "train.parquet"

_CANONICAL_EVAL_COLUMNS: tuple[str, ...] = (
    "unique_id",
    "user_id",
    "ds",
    "glucose",
    "basal",
    "bolus",
    "carbs",
    "hr",
    "steps",
    "study_group",
    "split",
    "event_type",
    "source_file",
)


def is_metabonet_path(path: Path) -> bool:
    """True when ``path`` is a parquet with MetaboNet's core columns."""
    if path.suffix.lower() != ".parquet" or not path.is_file():
        return False
    columns = set(pl.scan_parquet(path).collect_schema().names())
    return set(METABONET_REQUIRED_COLUMNS).issubset(columns)


def metabonet_columns(path: Path) -> list[str]:
    return list(pl.scan_parquet(path).collect_schema().names())


#: Dtypes for columns this loader tolerates being absent. Readers of the
#: canonical frame assume these, so a substituted null column must match.
_SUBSTITUTE_DTYPES: dict[str, pl.DataType] = {
    "CGM": pl.Float64,
    "id": pl.Utf8,
    "date": pl.Datetime("us"),
    "basal": pl.Float64,
    "bolus": pl.Float64,
    "carbs": pl.Float64,
    "insulin": pl.Float64,
    "heartrate": pl.Float64,
    "steps": pl.Float64,
    "source_file": pl.Utf8,
    "is_test": pl.Boolean,
    "meal_label": pl.Utf8,
}


def _scan_filtered(
    path: Path,
    *,
    sources: Sequence[str] | None,
    exclude_sources: Sequence[str] | None,
    extra: Sequence[str] = (),
) -> pl.LazyFrame:
    lf = pl.scan_parquet(path)
    schema = lf.collect_schema()
    missing = [c for c in METABONET_REQUIRED_COLUMNS if c not in schema]
    if missing:
        raise ValueError(f"Not a MetaboNet table (missing {missing}): {path}")

    wanted = [
        "CGM",
        "id",
        "date",
        "basal",
        "bolus",
        "carbs",
        "insulin",
        "heartrate",
        "steps",
        "source_file",
        "is_test",
        *extra,
    ]
    # A substituted column must carry the dtype its readers expect. `pl.lit(None)`
    # alone yields dtype Null, and every typed operation downstream then fails on
    # it -- `pl.col("is_test").any()` in _collapse_duplicates raises SchemaError,
    # "expected Boolean, got null". That made the missing-column support here a
    # promise the loader did not keep: a parquet without an optional column got a
    # crash rather than the nulls this branch intends.
    lf = lf.select(
        [
            pl.col(name) if name in schema
            else pl.lit(None, dtype=_SUBSTITUTE_DTYPES[name]).alias(name)
            for name in wanted
        ]
    )
    if sources:
        lf = lf.filter(pl.col("source_file").is_in(list(sources)))
    if exclude_sources:
        lf = lf.filter(~pl.col("source_file").is_in(list(exclude_sources)))
    return lf


def _ranked_user_ids(lf: pl.LazyFrame, max_subjects: int | None) -> list[str] | None:
    if max_subjects is None or max_subjects <= 0:
        return None
    ranked = (
        lf.group_by("user_id")
        .agg(
            (pl.col("basal").is_not_null() & (pl.col("basal") != 0)).any().alias("has_basal"),
            (pl.col("bolus").is_not_null() & (pl.col("bolus") != 0)).any().alias("has_bolus"),
            (pl.col("carbs").is_not_null() & (pl.col("carbs") != 0)).any().alias("has_carbs"),
            pl.len().alias("rows"),
        )
        .sort(
            ["has_basal", "has_bolus", "has_carbs", "rows"],
            descending=True,
        )
        .head(max_subjects)
        .collect(engine="streaming")
    )
    return ranked["user_id"].to_list()


def _sum_if_any(name: str) -> pl.Expr:
    return (
        pl.when(pl.col(name).is_not_null().any())
        .then(pl.col(name).sum())
        .otherwise(pl.lit(None))
        .alias(name)
    )


#: Keys that identify one observation. A second row with the same triple is a
#: duplicate reading to be merged, not a separate measurement.
DUPLICATE_KEYS: tuple[str, ...] = ("source_file", "id", "date")


def _has_adjacent_duplicates(lf: pl.LazyFrame) -> bool:
    """True when any two consecutive rows share :data:`DUPLICATE_KEYS`.

    **Precondition, not an observation: the frame must already be sorted on**
    :data:`DUPLICATE_KEYS`. On unsorted input this returns False for duplicates
    that are not adjacent, and the caller then skips a collapse it needed. The
    sort in ``to_canonical_frame`` is what makes this correct, so moving or
    dropping it silently stops duplicates being merged. ``test_metabonet_dedup``
    guards that by placing a duplicate far from its twin in the input file.

    Measured on the corpora we actually have -- train 132,772,529 rows, test
    22,069,548 rows, 1.0000 groups per row on each -- there are no duplicates at
    all, so today this returns False on both and the guarded collapse is
    output-identical to the old unconditional one. That is a property of this
    data, not of the format: the board's contract does not forbid a repeated
    reading, so the collapse stays rather than being deleted as dead code.

    The reason the group_by it guards is worth avoiding:
    a hash ``group_by`` on this triple builds one group per row -- measured
    1.0000 groups per row on every cohort in ``train.parquet`` -- so it costs a
    132.8M-entry hash table plus eight aggregation buffers to return its input
    unchanged. Measured on IOBP2 (8.3M rows, 0.65 GB frame): 1.72 GB without the
    group_by, 4.5 GB with it, and the streaming engine does not help because the
    hash table must hold every group regardless. Scaled to the full frame that
    is the difference between ~10 GB and ~65 GB, which is why a 64 GB CPU job
    was OOM-killed. Sorted adjacency answers the same question in one pass.
    """
    same = pl.all_horizontal(
        [pl.col(k) == pl.col(k).shift() for k in DUPLICATE_KEYS]
    )
    return bool(lf.select(same.any().alias("dup")).collect(engine="streaming")["dup"][0])


def _collapse_duplicates(lf: pl.LazyFrame, *, meal_label: bool = False) -> pl.LazyFrame:
    meal = [pl.col("meal_label").drop_nulls().first().alias("meal_label")] if meal_label else []
    return lf.group_by(list(DUPLICATE_KEYS)).agg(
        *meal,
        pl.col("CGM").mean().alias("CGM"),
        pl.col("basal").mean().alias("basal"),
        _sum_if_any("bolus"),
        _sum_if_any("carbs"),
        _sum_if_any("insulin"),
        pl.col("heartrate").mean().alias("heartrate"),
        _sum_if_any("steps"),
        pl.col("is_test").any().alias("is_test"),
    )


def to_canonical_frame(
    path: Path,
    *,
    sources: Sequence[str] | None = None,
    exclude_sources: Sequence[str] | None = None,
    max_subjects: int | None = None,
    keep_user_ids: Sequence[str] | None = None,
    holdout_fraction: float | None = DEFAULT_HOLDOUT_FRACTION,
    gap_split_minutes: int = GAP_SPLIT_MINUTES,
    unique_id_choice: str = "sequence_id",
    eval_split: str | None = None,
    meal_flag: bool = False,
    carb_grams: bool = False,
) -> pl.DataFrame:
    """Load MetaboNet parquet into the canonical eval schema.

    Canonical columns: unique_id, ds, glucose, basal (U/h), bolus, carbs, hr,
    steps, study_group, split, event_type.

    With ``meal_flag`` the ``carbs`` column holds a yes/no meal flag instead of grams: 1 at any
    row with carbohydrates above zero or a meal label, missing elsewhere. It is the one form of
    meal information every cohort shares with the annual file, which has labels and no grams
    (IOBP2 in ``train.parquet`` is the same), so without it those people's meals are invisible.
    """
    if holdout_fraction is not None and holdout_fraction != 0.0 and not (
        0.0 < holdout_fraction < 1.0
    ):
        raise ValueError(f"holdout_fraction must be in (0, 1), got {holdout_fraction}")
    if holdout_fraction is not None and holdout_fraction <= 0:
        holdout_fraction = None

    if meal_flag and carb_grams:
        raise ValueError("meal_flag and carb_grams are mutually exclusive")
    lf = _scan_filtered(path, sources=sources, exclude_sources=exclude_sources,
                        extra=("meal_label",) if meal_flag or carb_grams else ())
    lf = lf.with_columns(
        (pl.col("source_file").fill_null("unknown") + pl.lit(":") + pl.col("id").cast(pl.Utf8))
        .alias("user_id")
    )
    if keep_user_ids:
        lf = lf.filter(pl.col("user_id").is_in(list(keep_user_ids)))
    keep_ids = _ranked_user_ids(lf, max_subjects)
    if keep_ids is not None:
        lf = lf.filter(pl.col("user_id").is_in(keep_ids))

    # Sort first, then collapse only if there is anything to collapse. The sort
    # is needed regardless (the frame is emitted in (user_id, ds) order below),
    # so the check is close to free; the group_by it guards is not. See
    # _has_adjacent_duplicates for the measurements.
    lf = lf.sort(list(DUPLICATE_KEYS))
    if _has_adjacent_duplicates(lf):
        lf = _collapse_duplicates(lf, meal_label=meal_flag or carb_grams)
    # Numeric-carb files need no legacy label mapping (or its optional module).
    if carb_grams and "meal_label" in metabonet_columns(path):
        from metabonet.annual import meal_label_grams

        amount = pl.col("meal_label").replace_strict(meal_label_grams(), default=None, return_dtype=pl.Float64)
        lf = lf.with_columns(pl.coalesce(pl.col("carbs"), amount).alias("carbs"))
    insulin_fallback = pl.col("basal").is_null() & pl.col("bolus").is_null()
    lf = lf.with_columns(
        [
            pl.col("CGM").cast(pl.Float32).alias("glucose"),
            (pl.col("basal") * BASAL_U_PER_INTERVAL_TO_U_PER_HOUR)
            .cast(pl.Float32)
            .alias("basal"),
            pl.when(insulin_fallback)
            .then(pl.col("insulin"))
            .otherwise(pl.col("bolus"))
            .cast(pl.Float32)
            .clip(lower_bound=0.0)
            .alias("bolus"),
            (
                pl.when((pl.col("carbs").fill_null(0) > 0) | pl.col("meal_label").is_not_null())
                .then(pl.lit(1.0))
                .otherwise(pl.lit(None))
                if meal_flag else pl.col("carbs")
            ).cast(pl.Float32).alias("carbs"),
            pl.col("heartrate").cast(pl.Float32).alias("hr"),
            pl.col("steps").cast(pl.Float32).alias("steps"),
            pl.col("date").alias("ds"),
            pl.col("source_file").alias("study_group"),
            pl.lit("CGM").alias("event_type"),
            (
                pl.col("source_file").fill_null("unknown")
                + pl.lit(":")
                + pl.col("id").cast(pl.Utf8)
            ).alias("user_id"),
        ]
    ).select(
        "user_id",
        "ds",
        "glucose",
        "basal",
        "bolus",
        "carbs",
        "hr",
        "steps",
        "study_group",
        "is_test",
        "event_type",
        "source_file",
    )

    df = lf.sort(["user_id", "ds"]).collect(engine="streaming")
    if df.is_empty():
        return df.select(
            [
                pl.lit(None, dtype=pl.Utf8).alias("unique_id"),
                pl.lit(None, dtype=pl.Utf8).alias("user_id"),
                pl.lit(None, dtype=pl.Datetime).alias("ds"),
                pl.lit(None, dtype=pl.Float32).alias("glucose"),
                pl.lit(None, dtype=pl.Float32).alias("basal"),
                pl.lit(None, dtype=pl.Float32).alias("bolus"),
                pl.lit(None, dtype=pl.Float32).alias("carbs"),
                pl.lit(None, dtype=pl.Float32).alias("hr"),
                pl.lit(None, dtype=pl.Float32).alias("steps"),
                pl.lit(None, dtype=pl.Utf8).alias("study_group"),
                pl.lit(None, dtype=pl.Utf8).alias("split"),
                pl.lit(None, dtype=pl.Utf8).alias("event_type"),
                pl.lit(None, dtype=pl.Utf8).alias("source_file"),
            ]
        ).clear()

    dt_min = pl.col("ds").diff().over("user_id").dt.total_minutes()
    df = df.with_columns(
        (dt_min.fill_null(0) > gap_split_minutes).alias("_new_seg")
    ).with_columns(
        pl.col("_new_seg").cum_sum().over("user_id").alias("_seg")
    ).with_columns(
        (pl.col("user_id") + pl.lit(":") + pl.col("_seg").cast(pl.Utf8)).alias("unique_id")
    )

    has_official_test = bool(df["is_test"].any())
    if has_official_test:
        df = df.with_columns(
            pl.when(pl.col("is_test").fill_null(False))
            .then(pl.lit("test"))
            .otherwise(pl.lit("train"))
            .alias("split")
        )
    elif holdout_fraction:
        cutoffs = df.group_by("user_id").agg(
            pl.col("ds").quantile(1.0 - holdout_fraction).alias("_cut")
        )
        df = df.join(cutoffs, on="user_id", how="left").with_columns(
            pl.when(pl.col("ds") >= pl.col("_cut"))
            .then(pl.lit("test"))
            .otherwise(pl.lit("train"))
            .alias("split")
        ).drop("_cut")
    else:
        df = df.with_columns(pl.lit("train").alias("split"))

    uid_col = "unique_id" if unique_id_choice == "sequence_id" else "user_id"
    df = df.with_columns(pl.col(uid_col).alias("unique_id")).drop(["_new_seg", "_seg", "is_test"])

    if eval_split is not None:
        df = df.filter(pl.col("split") == eval_split)

    return df.select(_CANONICAL_EVAL_COLUMNS)


def to_source_table(frame: pl.DataFrame) -> pl.DataFrame:
    """Rename canonical eval columns to the SugarOne/GluMind CSV headers."""
    if frame.is_empty():
        return pl.DataFrame(
            schema={
                COL_SEQ: pl.Utf8,
                COL_USER: pl.Utf8,
                COL_TS_SHORT: pl.Utf8,
                COL_GLU: pl.Float32,
                COL_GLU_VALUE: pl.Float32,
                COL_BASAL: pl.Float32,
                COL_BOLUS: pl.Float32,
                COL_CARB: pl.Float32,
                COL_HR: pl.Float32,
                COL_STEPS: pl.Float32,
                COL_GROUP: pl.Utf8,
                COL_SPLIT: pl.Utf8,
                COL_EVENT: pl.Utf8,
            }
        )
    ts = pl.col("ds")
    if frame.schema["ds"] != pl.Utf8:
        ts = pl.col("ds").dt.strftime(TS_FORMAT)
    return frame.select(
        pl.col("unique_id").alias(COL_SEQ),
        pl.col("user_id").alias(COL_USER),
        ts.alias(COL_TS_SHORT),
        pl.col("glucose").alias(COL_GLU),
        pl.col("glucose").alias(COL_GLU_VALUE),
        pl.col("basal").alias(COL_BASAL),
        pl.col("bolus").alias(COL_BOLUS),
        pl.col("carbs").alias(COL_CARB),
        pl.col("hr").alias(COL_HR),
        pl.col("steps").alias(COL_STEPS),
        pl.col("study_group").alias(COL_GROUP),
        pl.col("split").alias(COL_SPLIT),
        pl.col("event_type").alias(COL_EVENT),
    )


def convert_metabonet(
    path: Path,
    *,
    out: Path,
    sources: Sequence[str] | None = None,
    exclude_sources: Sequence[str] | None = None,
    max_subjects: int | None = None,
    keep_user_ids: Sequence[str] | None = None,
    holdout_fraction: float | None = DEFAULT_HOLDOUT_FRACTION,
    unique_id_choice: str = "sequence_id",
) -> pl.DataFrame:
    """Convert MetaboNet parquet to a SugarOne-ready CSV or parquet."""
    frame = to_canonical_frame(
        path,
        sources=sources,
        exclude_sources=exclude_sources,
        max_subjects=max_subjects,
        keep_user_ids=keep_user_ids,
        holdout_fraction=holdout_fraction,
        unique_id_choice=unique_id_choice,
        eval_split=None,
    )
    table = to_source_table(frame)
    out.parent.mkdir(parents=True, exist_ok=True)
    suffix = out.suffix.lower()
    if suffix == ".parquet":
        table.write_parquet(out)
    elif suffix == ".csv":
        table.write_csv(out)
    else:
        raise ValueError(f"Unsupported output suffix {out.suffix}; use .csv or .parquet")
    return table


def load_eval_frame(
    path: Path,
    *,
    unique_id_choice: str,
    eval_split: str | None,
    max_subjects: int | None = None,
    sources: Sequence[str] | None = None,
    exclude_sources: Sequence[str] | None = None,
    holdout_fraction: float | None = DEFAULT_HOLDOUT_FRACTION,
) -> pl.DataFrame:
    """Canonical frame for ``glucose evaluate`` (already unique_id/ds/glucose/...)."""
    df = to_canonical_frame(
        path,
        sources=sources,
        exclude_sources=exclude_sources,
        max_subjects=max_subjects,
        holdout_fraction=holdout_fraction,
        unique_id_choice=unique_id_choice,
        eval_split=eval_split,
    )
    return df
