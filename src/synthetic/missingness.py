"""Punch the holes of real training people into a complete simulated glucose parquet.

The yearly simulated file carries a glucose, a basal rate, a bolus and a carbohydrate amount on
every step. A real training row often does not. This module measures those holes on a real
MetaboNet train file and copies them onto a simulated file, pairing each simulated person with
one real person, so a pretrain sees missing glucose, missing basal and unlogged meals and
boluses.

Each real person contributes four numbers. The glucose number is the share of their span that
is either a blank reading or a hole of at most one day. A hole longer than one day counts as
one day, because that is the history bridge the trainer already uses, and counting a multi-week
absence in full would delete the person. The basal number is the share of their rows with no
basal. The carbohydrate and bolus numbers are how many rows per day carry an amount. People
are drawn with probability proportional to how many rows they have, which is the weighting
behind the finding that 19 percent of training rows belong to people who never log
carbohydrates.

The masked-history loader keeps a glucose hole and a basal hole. It turns a carbohydrate or
bolus null back into zero. A person who logs neither still reaches the model as a missing
channel, which is the rule that file is read with. A meal removed from a day that keeps
another meal is read as no meal.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

STEP_MINUTES: int = 5
DAY_STEPS: int = 24 * 60 // STEP_MINUTES
MAX_GAP_STEPS: int = DAY_STEPS
MAX_GLUCOSE_MISSING: float = 0.5
BASAL_BLOCK_STEPS: int = 12
REQUIRED_COLUMNS: tuple[str, ...] = ("source_file", "id", "date", "CGM", "basal", "bolus", "carbs")

NOTE: str = (
    "Glucose and basal holes stay missing under the masked-history rule. "
    "A carbohydrate or bolus null is written back as zero by that loader, so a person who "
    "logs none of that channel is the case the model reads as missing, and a single deleted "
    "meal on a day that still has another meal is read as no meal."
)


@dataclass(frozen=True)
class Donor:
    """One real person's logging, weighted later by ``rows``."""

    key: str
    rows: int
    glucose_missing_share: float
    carb_rows_per_day: float
    bolus_rows_per_day: float
    basal_missing_share: float
    never_carbs: bool
    never_bolus: bool


@dataclass(frozen=True)
class MissingnessProfile:
    """The measured holes, plus the gap lengths used to paint glucose."""

    donors: tuple[Donor, ...]
    gap_lengths: tuple[int, ...]
    gap_weights: tuple[int, ...]

    @property
    def real_rows(self) -> int:
        return sum(donor.rows for donor in self.donors)

    def row_weighted(self, value_of: str) -> float:
        rows = self.real_rows
        if rows <= 0:
            return 0.0
        return sum(getattr(donor, value_of) * donor.rows for donor in self.donors) / rows

    def row_weighted_flag(self, flag: str) -> float:
        rows = self.real_rows
        if rows <= 0:
            return 0.0
        return sum(donor.rows for donor in self.donors if getattr(donor, flag)) / rows


def person_key(source: object, ident: object) -> str:
    return f"{source}:{ident}"


def event_keep_rate(real_per_day: float, sim_per_day: float, never: bool) -> float:
    """How many of a simulated person's events to leave, so the rate matches the real person.

    A person who never logs the channel keeps nothing. A simulated person who already logs
    no more than the real person keeps every event. Otherwise events are dropped until the
    two rates match.
    """
    if never or real_per_day <= 0.0:
        return 0.0
    if sim_per_day <= 0.0:
        return 1.0
    return min(1.0, real_per_day / sim_per_day)


def _require_columns(frame: pl.LazyFrame, kind: str) -> None:
    missing = sorted(set(REQUIRED_COLUMNS) - set(frame.collect_schema().names()))
    if missing:
        raise ValueError(f"{kind} parquet is missing columns: {missing}")


def _span_steps(t0: object, t1: object, n_rows: int) -> int:
    delta = t1 - t0  # type: ignore[operator]
    span = int(round(delta.total_seconds() / (STEP_MINUTES * 60.0))) + 1
    return max(span, n_rows, 1)


def _short_holes(dates: pl.DataFrame) -> tuple[pl.DataFrame, tuple[int, ...], tuple[int, ...]]:
    empty = pl.DataFrame(
        {"source_file": pl.Series([], dtype=dates.schema["source_file"]),
         "id": pl.Series([], dtype=dates.schema["id"]),
         "short_steps": pl.Series([], dtype=pl.Int64)}
    )
    if dates.is_empty():
        return empty, (), ()
    gaps = dates.with_columns(
        pl.col("date").diff().over(["source_file", "id"]).dt.total_seconds().alias("gap_s")
    ).filter(pl.col("gap_s") > STEP_MINUTES * 60)
    if gaps.is_empty():
        return empty, (), ()
    gaps = gaps.with_columns(
        ((pl.col("gap_s") / 60.0 / STEP_MINUTES) - 1.0).round(0).cast(pl.Int64).clip(1, MAX_GAP_STEPS).alias("gap_steps")
    )
    per_person = gaps.group_by("source_file", "id").agg(pl.col("gap_steps").sum().alias("short_steps"))
    histogram = gaps.group_by("gap_steps").len().sort("gap_steps")
    lengths = tuple(int(v) for v in histogram.get_column("gap_steps").to_list())
    weights = tuple(int(v) for v in histogram.get_column("len").to_list())
    return per_person, lengths, weights


def measure_profile(frame: pl.LazyFrame) -> MissingnessProfile:
    """Measure one donor per real person, and the histogram of holes up to one day."""
    _require_columns(frame, "real")
    stats = (
        frame.group_by("source_file", "id")
        .agg(
            pl.len().alias("n"),
            pl.col("date").min().alias("t0"),
            pl.col("date").max().alias("t1"),
            pl.col("CGM").is_not_null().sum().alias("glu"),
            (pl.col("carbs").fill_null(0) > 0).sum().alias("carb_rows"),
            (pl.col("bolus").fill_null(0) > 0).sum().alias("bolus_rows"),
            pl.col("basal").is_not_null().sum().alias("basal_rows"),
        )
        .collect(engine="streaming")
    )
    dates = frame.select("source_file", "id", "date").collect(engine="streaming").sort(["source_file", "id", "date"])
    short, lengths, weights = _short_holes(dates)
    stats = stats.join(short, on=["source_file", "id"], how="left").with_columns(pl.col("short_steps").fill_null(0))
    donors: list[Donor] = []
    for row in stats.iter_rows(named=True):
        n_rows = int(row["n"])
        if n_rows <= 0:
            continue
        span = _span_steps(row["t0"], row["t1"], n_rows)
        days = span / DAY_STEPS
        null_glucose = n_rows - int(row["glu"])
        glucose_share = (int(row["short_steps"]) + null_glucose) / span
        donors.append(Donor(
            key=person_key(row["source_file"], row["id"]),
            rows=n_rows,
            glucose_missing_share=float(min(MAX_GLUCOSE_MISSING, max(0.0, glucose_share))),
            carb_rows_per_day=float(row["carb_rows"]) / days,
            bolus_rows_per_day=float(row["bolus_rows"]) / days,
            basal_missing_share=float(min(1.0, max(0.0, 1.0 - int(row["basal_rows"]) / n_rows))),
            never_carbs=int(row["carb_rows"]) == 0,
            never_bolus=int(row["bolus_rows"]) == 0,
        ))
    if not donors:
        raise ValueError("real parquet has no people")
    return MissingnessProfile(donors=tuple(donors), gap_lengths=lengths, gap_weights=weights)


def assign_donors(sim_keys: list[str], profile: MissingnessProfile, seed: int) -> dict[str, str]:
    """Pair each simulated person with one real person, weighted by the real person's rows."""
    if not sim_keys:
        raise ValueError("simulated parquet has no people")
    weights = np.array([donor.rows for donor in profile.donors], dtype=np.float64)
    if float(weights.sum()) <= 0.0:
        raise ValueError("real parquet has no rows to copy missingness from")
    weights /= weights.sum()
    rng = np.random.default_rng(seed)
    donor_keys = [donor.key for donor in profile.donors]
    chosen = rng.choice(len(donor_keys), size=len(sim_keys), p=weights)
    return {sim_key: donor_keys[int(i)] for sim_key, i in zip(sorted(sim_keys), chosen)}


def _rng_for(seed: int, key: str) -> np.random.Generator:
    digest = hashlib.sha256(f"{seed}|{key}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def _rows_per_day(values: np.ndarray, span_steps: int) -> float:
    days = max(span_steps, 1) / DAY_STEPS
    positive = np.isfinite(values) & (values > 0)
    return float(positive.sum()) / days


def drop_positive_runs(values: np.ndarray, keep_rate: float, rng: np.random.Generator) -> np.ndarray:
    """Set dropped carbohydrate or bolus events to NaN. A run is one contiguous logged event."""
    out = np.array(values, dtype=np.float64, copy=True)
    positive = np.isfinite(out) & (out > 0)
    if keep_rate >= 1.0 or not positive.any():
        return out
    if keep_rate <= 0.0:
        out[positive] = np.nan
        return out
    padded = np.concatenate([np.array([False]), positive, np.array([False])])
    changes = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    for start, end in zip(starts, ends, strict=True):
        if float(rng.random()) > keep_rate:
            out[int(start):int(end)] = np.nan
    return out


def glucose_holes(
    n: int,
    missing_share: float,
    lengths: np.ndarray,
    weights: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Contiguous glucose holes whose expected share is ``missing_share``. One reading always remains."""
    missing = np.zeros(n, dtype=bool)
    if n == 0 or missing_share <= 0.0:
        return missing
    if lengths.size == 0:
        lengths = np.array([1], dtype=np.int64)
        weights = np.array([1.0], dtype=np.float64)
    probs = weights / weights.sum()
    mean_len = max(float(np.average(lengths, weights=probs)), 1.0)
    starts = np.flatnonzero(rng.random(n) < min(0.5, missing_share / mean_len))
    if starts.size:
        drawn = rng.choice(lengths, size=int(starts.size), p=probs)
        for index, length in zip(starts, drawn, strict=True):
            missing[int(index):int(index) + int(length)] = True
    if bool(missing.all()):
        missing[0] = False
    return missing


def basal_holes(n: int, missing_share: float, rng: np.random.Generator) -> np.ndarray:
    """Hour-long basal holes, so a missing basal is a stretch and not a single step."""
    missing = np.zeros(n, dtype=bool)
    if n == 0 or missing_share <= 0.0:
        return missing
    n_blocks = (n + BASAL_BLOCK_STEPS - 1) // BASAL_BLOCK_STEPS
    for block, drop in enumerate(rng.random(n_blocks) < missing_share):
        if drop:
            start = block * BASAL_BLOCK_STEPS
            missing[start:start + BASAL_BLOCK_STEPS] = True
    return missing[:n]


def _as_float(values: pl.Series) -> np.ndarray:
    return values.cast(pl.Float64).fill_null(np.nan).to_numpy().astype(np.float64, copy=False)


def _nan_to_null(name: str, values: np.ndarray) -> pl.Series:
    return pl.Series(name, values).fill_nan(None)


def mask_frame(
    frame: pl.DataFrame,
    assignment: dict[str, str],
    donors: dict[str, Donor],
    gap_lengths: np.ndarray,
    gap_weights: np.ndarray,
    seed: int,
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Return the frame with holes painted, and counts of what was removed."""
    counts = {"rows": 0, "cgm_null": 0, "basal_null": 0, "carbs_null": 0, "bolus_null": 0,
              "people": 0, "people_without_carbs": 0, "people_without_bolus": 0}
    parts: list[pl.DataFrame] = []
    for (source, ident), part in frame.group_by(["source_file", "id"], maintain_order=True):
        key = person_key(source, ident)
        donor = donors[assignment[key]]
        part = part.sort("date")
        cgm = _as_float(part.get_column("CGM"))
        basal = _as_float(part.get_column("basal"))
        bolus = _as_float(part.get_column("bolus"))
        carbs = _as_float(part.get_column("carbs"))
        span = _span_steps(part.get_column("date").min(), part.get_column("date").max(), part.height)
        rng = _rng_for(seed, key)
        cgm_missing = glucose_holes(part.height, donor.glucose_missing_share, gap_lengths, gap_weights, rng)
        basal_missing = basal_holes(part.height, donor.basal_missing_share, rng)
        carbs = drop_positive_runs(
            carbs, event_keep_rate(donor.carb_rows_per_day, _rows_per_day(carbs, span), donor.never_carbs), rng,
        )
        bolus = drop_positive_runs(
            bolus, event_keep_rate(donor.bolus_rows_per_day, _rows_per_day(bolus, span), donor.never_bolus), rng,
        )
        cgm = cgm.copy()
        basal = basal.copy()
        cgm[cgm_missing] = np.nan
        basal[basal_missing] = np.nan
        painted = part.with_columns(
            _nan_to_null("CGM", cgm),
            _nan_to_null("basal", basal),
            _nan_to_null("bolus", bolus),
            _nan_to_null("carbs", carbs),
        )
        counts["rows"] += part.height
        counts["people"] += 1
        counts["cgm_null"] += int(np.isnan(cgm).sum())
        counts["basal_null"] += int(np.isnan(basal).sum())
        counts["carbs_null"] += int(np.isnan(carbs).sum())
        counts["bolus_null"] += int(np.isnan(bolus).sum())
        if not np.any(np.isfinite(carbs) & (carbs > 0)):
            counts["people_without_carbs"] += 1
        if not np.any(np.isfinite(bolus) & (bolus > 0)):
            counts["people_without_bolus"] += 1
        parts.append(painted)
    if not parts:
        return frame.clear(), counts
    return pl.concat(parts, how="vertical"), counts


def _profile_payload(profile: MissingnessProfile, applied: dict[str, int], seed: int) -> dict[str, object]:
    return {
        "seed": seed,
        "donors": len(profile.donors),
        "real_rows": profile.real_rows,
        "row_weighted_never_carb_share": profile.row_weighted_flag("never_carbs"),
        "row_weighted_never_bolus_share": profile.row_weighted_flag("never_bolus"),
        "row_weighted_glucose_missing_share": profile.row_weighted("glucose_missing_share"),
        "row_weighted_basal_missing_share": profile.row_weighted("basal_missing_share"),
        "gap_length_steps": [
            {"steps": length, "count": weight}
            for length, weight in zip(profile.gap_lengths, profile.gap_weights, strict=True)
        ],
        "cap_glucose_missing_share": MAX_GLUCOSE_MISSING,
        "cap_gap_steps": MAX_GAP_STEPS,
        "applied": applied,
        "note": NOTE,
    }


def write_masked(real: Path, sim: Path, out: Path, profile_path: Path, seed: int, batch_people: int = 20) -> dict[str, object]:
    """Write the masked parquet and a JSON profile of the rates that were measured and applied."""
    real_lf = pl.scan_parquet(real)
    sim_lf = pl.scan_parquet(sim)
    profile = measure_profile(real_lf)
    _require_columns(sim_lf, "simulated")
    people = sim_lf.select("source_file", "id").unique().collect(engine="streaming").sort(["source_file", "id"])
    sim_keys = [person_key(source, ident) for source, ident in zip(people["source_file"], people["id"], strict=True)]
    assignment = assign_donors(sim_keys, profile, seed)
    donors = {donor.key: donor for donor in profile.donors}
    lengths = np.array(profile.gap_lengths, dtype=np.int64)
    weights = np.array(profile.gap_weights, dtype=np.float64)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    writer: pq.ParquetWriter | None = None
    applied = {"rows": 0, "cgm_null": 0, "basal_null": 0, "carbs_null": 0, "bolus_null": 0,
               "people": 0, "people_without_carbs": 0, "people_without_bolus": 0}
    done = 0
    for source in people.get_column("source_file").unique(maintain_order=True).to_list():
        ids = people.filter(pl.col("source_file") == source).get_column("id").to_list()
        for start in range(0, len(ids), batch_people):
            chunk = ids[start:start + batch_people]
            frame = sim_lf.filter(
                (pl.col("source_file") == source) & pl.col("id").is_in(chunk)
            ).collect(engine="streaming")
            masked, counts = mask_frame(frame, assignment, donors, lengths, weights, seed)
            for name, count in counts.items():
                applied[name] += count
            table = masked.to_arrow()
            if writer is None:
                writer = pq.ParquetWriter(out, table.schema)
            writer.write_table(table)
            done += len(chunk)
            print(f"masked {done} of {len(sim_keys)} simulated people", flush=True)
    if writer is None:
        raise ValueError("simulated parquet has no people")
    writer.close()
    payload = _profile_payload(profile, applied, seed)
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    profile_path.write_text(json.dumps(payload, indent=2) + "\n")
    return payload
