"""Profile the local AI-READI CSV without fitting generators or changing splits.

Run: python -m synthetic.ai_readi_reference
Reference bands give each eligible person equal weight. Glucose observation
flags, not the row-level Event Type, determine the primary glucose mask.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl


GROUPS = {
    "healthy": "Healthy",
    "pre_diabetes_lifestyle_controlled": "Pre-T2DM",
    "oral_medication_and_or_non_insulin_injectable_medication_controlled": "Oral-T2DM",
    "insulin_dependent": "Insulin-T2DM",
}
FEATURES = {
    "glucose": ("Glucose Value (mg/dL)", "Glucose Observed"),
    "heart_rate": ("Heart Rate", "HR Observed"),
    "steps": ("Step Count", "Steps Observed"),
    "active_calories": ("Active Calories (kcal)", "kcal_observed"),
    "stress": ("Stress Level", "stress_observed"),
    "respiratory_rate": ("Respiratory Rate", "resp_observed"),
    "oxygen_saturation": ("Oxygen Saturation (%)", "spo2_observed"),
}
MIN_PERSON_OBSERVATIONS = 288
MIN_DAILY_OBSERVATIONS = 231  # ceil(0.8 * 288), including boundary days


def band(values) -> dict:
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if not a.size:
        return {"n": 0}
    p = np.percentile(a, [1, 5, 10, 25, 50, 75, 90, 95, 99])
    return {"n": int(a.size), **{f"p{k}": float(v) for k, v in
            zip([1, 5, 10, 25, 50, 75, 90, 95, 99], p)},
            "iqr": float(p[5] - p[3])}


def correlation(a: np.ndarray, b: np.ndarray, minimum: int) -> float:
    if len(a) < minimum or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def glucose_metrics(times: np.ndarray, values: np.ndarray, sequences: np.ndarray) -> dict:
    """Sorted unique second timestamps; NaN glucose stays missing, never filled.

    Step differences require exactly five minutes and the same sequence. Hourly
    correlation uses exact one-hour endpoints within a sequence, with no filling.
    """
    times = np.asarray(times, dtype=np.int64)
    values = np.asarray(values, dtype=float)
    sequences = np.asarray(sequences)
    seen = np.isfinite(values) & (values > 0)
    g = values[seen]
    out = {"observed_readings": int(g.size)}
    if g.size < MIN_PERSON_OBSERVATIONS:
        return out
    pairs = seen[1:] & seen[:-1] & (np.diff(times) == 300) & (sequences[1:] == sequences[:-1])
    # Do not use a positional shift across a missing timestamp or a sequence cut.
    idx = np.searchsorted(times, times - 3600)
    hourly = seen & seen[idx] & (times[idx] == times - 3600) & (sequences[idx] == sequences)
    out.update({
        "mean_glucose": float(g.mean()),
        "sd_glucose": float(g.std(ddof=0)),
        "cv": float(100 * g.std(ddof=0) / g.mean()),
        "tir_70_180": float(100 * ((g >= 70) & (g <= 180)).mean()),
        "tbr_70": float(100 * (g < 70).mean()),
        "tbr_54": float(100 * (g < 54).mean()),
        "tar_180": float(100 * (g > 180).mean()),
        "tar_250": float(100 * (g > 250).mean()),
        "mean_abs_step": float(np.abs(np.diff(values))[pairs].mean()) if pairs.any() else float("nan"),
        "five_minute_pairs": int(pairs.sum()),
        "autocorr_1h": correlation(values[hourly], values[idx[hourly]], 101),
        "hourly_pairs": int(hourly.sum()),
        "glucose_p05": float(np.percentile(g, 5)),
        "glucose_p95": float(np.percentile(g, 95)),
    })
    return out


def daily_metrics(days: np.ndarray, means: np.ndarray) -> dict:
    """Daily features require >=3 qualified days; lag requires >=3 adjacent pairs."""
    days, means = np.asarray(days), np.asarray(means, dtype=float)
    out = {"qualified_days": int(len(days))}
    if len(days) >= 3:
        adjacent = np.diff(days) == 1
        out.update({
            "within_person_daily_mean_sd": float(means.std(ddof=1)),
            "daily_mean_lag1": correlation(means[:-1][adjacent], means[1:][adjacent], 3),
            "adjacent_day_pairs": int(adjacent.sum()),
        })
    return out


def clean_json(value):
    if isinstance(value, dict):
        return {k: clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def profile(path: Path) -> dict:
    q = pl.scan_csv(path, infer_schema_length=10_000)
    schema = q.collect_schema()
    numeric_cols = {c for pair in FEATURES.values() for c in pair}
    df = q.with_columns([pl.col(c).cast(pl.Float64, strict=False) for c in numeric_cols]).collect()
    # Metadata contracts must be checked before any aggregation hides conflicts.
    people = df.group_by("User ID").agg(
        pl.col("Study Group").n_unique().alias("groups"),
        pl.col("Recommended Split").n_unique().alias("splits"),
        pl.col("Age").n_unique().alias("ages"),
    )
    conflicts = people.filter((pl.col("groups") != 1) | (pl.col("splits") != 1) | (pl.col("ages") != 1))
    if conflicts.height:
        raise ValueError("Person metadata conflict: cannot define independent cohort/split bands")
    seq_conflicts = df.group_by("sequence_id").agg(pl.col("User ID").n_unique().alias("n")).filter(pl.col("n") != 1)
    if seq_conflicts.height:
        raise ValueError("sequence_id is not unique to a person")

    coverage = {}
    for key, (value, flag) in FEATURES.items():
        valid = pl.col(value).is_finite().fill_null(False)
        marked = (pl.col(flag) == 1).fill_null(False)
        coverage[key] = df.select(
            valid.sum().alias("finite_values"), marked.sum().alias("flag_one"),
            (valid & marked).sum().alias("finite_and_flag_one"),
            (valid & ~marked).sum().alias("finite_without_flag_one"),
            (marked & ~valid).sum().alias("flag_one_without_finite_value"),
            pl.col(flag).null_count().alias("flag_null"),
            (~pl.col(flag).is_in([0, 1]) & pl.col(flag).is_not_null()).sum().alias("unexpected_flag_values"),
        ).row(0, named=True)

    group_counts = df.group_by("Study Group", "Recommended Split").agg(
        pl.len().alias("rows"), pl.col("User ID").n_unique().alias("people"),
        pl.col("sequence_id").n_unique().alias("sequences"),
        (pl.col("Glucose Observed") == 1).sum().alias("observed_glucose_rows"),
    ).sort("Study Group", "Recommended Split").to_dicts()
    flag_events = df.group_by("Event Type", "Glucose Observed").len().sort("Event Type", "Glucose Observed").to_dicts()
    frame = df.select(
        pl.col("User ID").alias("person"), pl.col("sequence_id").alias("sequence"),
        pl.col("Study Group").alias("group"), pl.col("Recommended Split").alias("split"),
        pl.col("Age").alias("age"), pl.col("Event Type").alias("event"),
        pl.col("Timestamp (YYYY-MM-DDThh:mm:ss)").str.to_datetime(strict=False).alias("time"),
        pl.when((pl.col("Glucose Observed") == 1) & pl.col("Glucose Value (mg/dL)").is_finite()
                & (pl.col("Glucose Value (mg/dL)") > 0))
        .then(pl.col("Glucose Value (mg/dL)")).otherwise(None).alias("glucose"),
    ).sort("person", "time")
    invalid_times = frame["time"].null_count()
    duplicates = frame.select(pl.struct("person", "time").is_duplicated().sum()).item()
    if invalid_times or duplicates:
        raise ValueError(f"Invalid timestamps={invalid_times}; rows on duplicate person/time keys={duplicates}")
    frame = frame.with_columns((pl.col("time").cast(pl.Int64) // 1_000_000).alias("seconds"))
    frame = frame.with_columns((pl.col("seconds") // 86400).alias("day"), pl.col("time").dt.hour().alias("hour"))

    day_frame = frame.group_by("person", "group", "split", "day").agg(
        pl.len().alias("rows"), pl.col("glucose").count().alias("observed"),
        pl.col("glucose").mean().alias("mean_glucose"),
    )
    qualified = day_frame.filter((pl.col("observed") >= MIN_DAILY_OBSERVATIONS) & (pl.col("rows") <= 288))
    daily_by_person = {}
    for (person,), f in qualified.sort("person", "day").group_by("person", maintain_order=True):
        daily_by_person[person] = daily_metrics(f["day"].to_numpy(), f["mean_glucose"].to_numpy())

    summaries, deltas, cadence = [], [], []
    for (person,), f in frame.group_by("person", maintain_order=True):
        t, g, seq = f["seconds"].to_numpy(), f["glucose"].to_numpy(), f["sequence"].to_numpy()
        d = np.diff(t)
        within_seq = seq[1:] == seq[:-1]
        cadence.append(d[within_seq])
        m = glucose_metrics(t, g, seq)
        m.update(daily_by_person.get(person, {"qualified_days": 0}))
        m.update({"person": person, "group": f["group"][0], "split": f["split"][0], "age": f["age"][0],
                  "rows": f.height, "sequences": f["sequence"].n_unique(),
                  "span_days": float((t[-1] - t[0] + 300) / 86400),
                  "observed_day_equivalents": float(np.isfinite(g).sum() / 288),
                  "long_gaps_over_30min": int((d > 1800).sum())})
        summaries.append(m)
        conservative = np.where(f["event"].to_numpy() == "AI_READY", g, np.nan)
        m2 = glucose_metrics(t, conservative, seq)
        if "mean_glucose" in m and "mean_glucose" in m2:
            deltas.append({"group": m["group"], "split": m["split"],
                           "mean_glucose_delta": m2["mean_glucose"] - m["mean_glucose"],
                           "cv_delta": m2["cv"] - m["cv"]})

    hourly_person = frame.filter(pl.col("glucose").is_not_null()).group_by("person", "group", "split", "hour").agg(
        pl.col("glucose").mean().alias("mean_glucose"), pl.len().alias("observations"))
    refs = {}
    for scope in ("train", "all_descriptive"):
        refs[scope] = {}
        for group in sorted(frame["group"].unique().to_list()):
            rows = [m for m in summaries if m["group"] == group and (scope == "all_descriptive" or m["split"] == "train")]
            eligible = [m for m in rows if "mean_glucose" in m]
            metrics = sorted(set().union(*(m.keys() for m in eligible)) - {"person", "group", "split"})
            bands = {name: band([m.get(name, np.nan) for m in eligible]) for name in metrics}
            eligible_ids = [m["person"] for m in eligible]
            h = hourly_person.filter((pl.col("group") == group) & pl.col("person").is_in(eligible_ids))
            if scope == "train":
                h = h.filter(pl.col("split") == "train")
            sensitivity = [m for m in deltas if m["group"] == group and (scope == "all_descriptive" or m["split"] == "train")]
            refs[scope][group] = {
                "canonical_label_from_repository": GROUPS.get(group, group),
                "people": len(rows), "eligible_people": len(eligible),
                "rows": sum(m["rows"] for m in rows),
                "observed_glucose_rows": sum(m["observed_readings"] for m in rows),
                "between_person_mean_glucose_sd": float(np.std([m["mean_glucose"] for m in eligible], ddof=1)),
                "bands": bands,
                "hourly_person_mean_glucose_bands": {str(hour): band(h.filter(pl.col("hour") == hour)["mean_glucose"].to_numpy()) for hour in range(24)},
                "sensitivity_AI_READY_only_minus_primary": {
                    name: band([m[name] for m in sensitivity]) for name in ("mean_glucose_delta", "cv_delta")},
            }

    d = np.concatenate(cadence)
    observed = frame["glucose"].drop_nulls().to_numpy()
    sequences = frame.group_by("sequence").agg(
        pl.len().alias("rows"), ((pl.col("seconds").max() - pl.col("seconds").min() + 300) / 86400).alias("span_days"))
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return clean_json({
        "created_utc": datetime.now(timezone.utc).isoformat(), "profile_version": 1,
        "source": {"path": path.as_posix(), "bytes": path.stat().st_size, "sha256": digest.hexdigest(),
                   "columns": {k: str(v) for k, v in schema.items()}},
        "method": {"glucose_mask": "Glucose Observed == 1 and finite positive glucose; no filling",
                   "person_min_observed_readings": MIN_PERSON_OBSERVATIONS,
                   "daily_min_observed_readings": MIN_DAILY_OBSERVATIONS,
                   "daily_mean_sd_min_days": 3, "daily_lag1_min_adjacent_pairs": 3,
                   "person_glucose_sd_ddof": 0, "daily_mean_sd_ddof": 1,
                   "primary_reference_scope": "train", "band_weighting": "equal people, not equal rows",
                   "unavailable_metrics": ["carbs_per_day", "tdd", "basal_share", "boluses_per_day", "meal_rise"],
                   "diagnosis": "No explicit T1 label. Repository maps insulin_dependent to Insulin-T2DM; raw CSV does not independently confirm diagnosis.",
                   "timestamp_timezone": "unspecified; calendar/hour features use supplied naive timestamps"},
        "inventory": {"rows": frame.height, "people": len(summaries), "sequences": sequences.height,
                      "group_split_counts": group_counts, "person_metadata_conflicts": conflicts.height,
                      "sequence_identity_conflicts": seq_conflicts.height,
                      "duplicate_person_timestamp_rows": int(duplicates), "invalid_timestamps": invalid_times},
        "quality": {"feature_coverage": coverage, "event_glucose_flag_counts": flag_events,
                    "observed_glucose_min": float(observed.min()), "observed_glucose_max": float(observed.max()),
                    "observed_glucose_at_40": int((observed == 40).sum()),
                    "observed_glucose_at_400": int((observed == 400).sum()),
                    "observed_glucose_below_40": int((observed < 40).sum()),
                    "rows_off_five_minute_grid": int(frame.filter(pl.col("seconds") % 300 != 0).height),
                    "within_sequence_intervals": {"count": len(d), "exact_300_seconds": int((d == 300).sum()),
                                                   "non_300_seconds": int((d != 300).sum()), "seconds": band(d)},
                    "qualified_calendar_days": qualified.height, "all_calendar_days_with_rows": day_frame.height,
                    "sequences_span_days": band(sequences["span_days"].to_numpy())},
        "references": refs,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/input/metabonet/ai_ready_full4.csv"))
    parser.add_argument("--output", type=Path, default=Path("docs/synthetic/AI_READI_REFERENCE.json"))
    args = parser.parse_args()
    result = profile(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "inventory": result["inventory"], "quality": result["quality"]}, indent=2))


if __name__ == "__main__":
    main()
