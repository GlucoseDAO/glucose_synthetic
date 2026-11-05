"""Compare between-person and within-person spread of train.parquet with a v4 cohort.

Writes ``docs/synthetic/VARIABILITY_VS_TRAIN.json``. The synthetic cohort is a normal
draw from the v4 generator (published patient, jitter, behaviour), not the midpoint
person used for the one-knob sweep.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from synthetic.generators.uva_padova import Tuning, generate

TRAIN = Path("data/input/metabonet/train.parquet")
SYNTH = Path("data/input/metabonet/_variability_synth.parquet")
GLUCOSE = ("mean_g", "std_g", "min_g", "max_g", "tbr70", "tar180", "tar250")
TREATMENT = ("carbs", "bolus", "basal", "n_bolus", "n_meals")
FEATURES = GLUCOSE + TREATMENT
MIN_CGM = 200
MIN_DAYS = 8


def day_table(path: Path) -> pl.DataFrame:
    """One row per person-day with enough sensor readings to stand for a day."""
    return (
        pl.scan_parquet(path)
        .with_columns(pl.col("date").dt.truncate("1d").alias("day"))
        .group_by(["id", "day"])
        .agg(
            pl.col("CGM").drop_nulls().mean().alias("mean_g"),
            pl.col("CGM").drop_nulls().std().alias("std_g"),
            pl.col("CGM").drop_nulls().min().alias("min_g"),
            pl.col("CGM").drop_nulls().max().alias("max_g"),
            (pl.col("CGM") < 70).drop_nulls().mean().alias("tbr70"),
            (pl.col("CGM") > 180).drop_nulls().mean().alias("tar180"),
            (pl.col("CGM") > 250).drop_nulls().mean().alias("tar250"),
            pl.col("carbs").fill_null(0.0).sum().alias("carbs"),
            pl.col("bolus").fill_null(0.0).sum().alias("bolus"),
            pl.col("basal").fill_null(0.0).sum().alias("basal"),
            (pl.col("bolus").fill_null(0.0) > 0.05).sum().alias("n_bolus"),
            (pl.col("carbs").fill_null(0.0) >= 10).sum().alias("n_meals"),
            pl.col("CGM").is_not_null().sum().alias("n_cgm"),
        )
        .filter((pl.col("n_cgm") >= MIN_CGM) & pl.col("mean_g").is_between(40, 400))
        .with_columns(
            (pl.col("tbr70") * 100).alias("tbr70"),
            (pl.col("tar180") * 100).alias("tar180"),
            (pl.col("tar250") * 100).alias("tar250"),
        )
        .collect()
    )


def _matrix(frame: pl.DataFrame, ids: list[str]) -> dict[str, np.ndarray]:
    """Days of each person, restricted to ``ids``, in feature order."""
    sub = frame.filter(pl.col("id").is_in(ids)).sort(["id", "day"])
    out: dict[str, np.ndarray] = {}
    for part in sub.partition_by("id", maintain_order=True):
        out[str(part["id"][0])] = part.select(list(FEATURES)).to_numpy().astype(float)
    return out


def variance_parts(by_id: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    """Between-person SD of person means, and the median within-person day SD."""
    means = []
    within = []
    for values in by_id.values():
        if len(values) < MIN_DAYS:
            continue
        means.append(np.nanmean(values, axis=0))
        within.append(np.nanstd(values, axis=0, ddof=1))
    mean_m = np.vstack(means)
    within_m = np.vstack(within)
    parts: dict[str, dict[str, float]] = {}
    for i, name in enumerate(FEATURES):
        parts[name] = {
            "between_sd": float(np.nanstd(mean_m[:, i], ddof=1)),
            "within_sd_median": float(np.nanmedian(within_m[:, i])),
            "person_p10": float(np.nanpercentile(mean_m[:, i], 10)),
            "person_median": float(np.nanmedian(mean_m[:, i])),
            "person_p90": float(np.nanpercentile(mean_m[:, i], 90)),
            "n_people": int(len(mean_m)),
        }
    return parts


def person_means(by_id: dict[str, np.ndarray]) -> np.ndarray:
    rows = [np.nanmean(values, axis=0) for values in by_id.values() if len(values) >= MIN_DAYS]
    return np.vstack(rows)


def within_scale(by_id: dict[str, np.ndarray]) -> np.ndarray:
    scales = [np.nanstd(values, axis=0, ddof=1) for values in by_id.values() if len(values) >= MIN_DAYS]
    return np.nanmedian(np.vstack(scales), axis=0)


def packing(means: np.ndarray, scale: np.ndarray, rms: float) -> int:
    """How many person-means sit more than ``rms`` within-person SDs apart.

    Greedy, in a fixed order. A later person who falls inside an earlier ball is the
    same user at this resolution.
    """
    z = (means - np.nanmean(means, axis=0)) / np.where(scale < 1e-6, 1.0, scale)
    z = np.where(np.isfinite(z), z, 0.0)
    limit = rms * np.sqrt(z.shape[1])
    kept: list[np.ndarray] = []
    for row in z:
        if not kept:
            kept.append(row)
            continue
        dist = np.linalg.norm(np.vstack(kept) - row, axis=1)
        if float(dist.min()) > limit:
            kept.append(row)
    return len(kept)


def block_drift(by_id: dict[str, np.ndarray], scale_mean_g: float) -> dict[str, float]:
    """SD of 14-day block means of glucose, in units of the within-person day SD."""
    ratios = []
    for values in by_id.values():
        if len(values) < 28:
            continue
        g = values[:, 0]
        n_blocks = len(g) // 14
        blocks = g[: n_blocks * 14].reshape(n_blocks, 14).mean(axis=1)
        if scale_mean_g <= 0:
            continue
        ratios.append(float(np.std(blocks, ddof=1) / scale_mean_g))
    arr = np.array(ratios, dtype=float)
    return {
        "n_people": int(len(arr)),
        "median_block_sd_over_day_sd": float(np.median(arr)) if len(arr) else float("nan"),
        "p90_block_sd_over_day_sd": float(np.percentile(arr, 90)) if len(arr) else float("nan"),
    }


def lag1(frame: pl.DataFrame) -> float:
    """Median within-person correlation of daily mean glucose on successive calendar days."""
    paired = (
        frame.sort(["id", "day"])
        .with_columns(
            pl.col("mean_g").shift(1).over("id").alias("prev"),
            pl.col("day").diff().over("id").dt.total_days().alias("gap"),
        )
        .filter(pl.col("gap") == 1)
    )
    cors = []
    for _, part in paired.group_by("id"):
        if part.height < 8:
            continue
        a = part["prev"].to_numpy()
        b = part["mean_g"].to_numpy()
        if np.std(a) < 1e-6 or np.std(b) < 1e-6:
            continue
        cors.append(float(np.corrcoef(a, b)[0, 1]))
    return float(np.median(cors)) if cors else float("nan")


def spread_row(real: dict[str, float], synth: dict[str, float]) -> dict[str, float]:
    width_r = real["person_p90"] - real["person_p10"]
    width_s = synth["person_p90"] - synth["person_p10"]
    return {
        "real_between_sd": real["between_sd"],
        "synth_between_sd": synth["between_sd"],
        "between_sd_ratio": synth["between_sd"] / real["between_sd"] if real["between_sd"] else float("nan"),
        "real_within_sd": real["within_sd_median"],
        "synth_within_sd": synth["within_sd_median"],
        "within_sd_ratio": synth["within_sd_median"] / real["within_sd_median"] if real["within_sd_median"] else float("nan"),
        "real_p10": real["person_p10"],
        "real_median": real["person_median"],
        "real_p90": real["person_p90"],
        "synth_p10": synth["person_p10"],
        "synth_median": synth["person_median"],
        "synth_p90": synth["person_p90"],
        "p10_p90_width_ratio": width_s / width_r if width_r else float("nan"),
    }


def main() -> None:
    root = Path(__file__).resolve().parents[3]
    began = time.perf_counter()
    if not SYNTH.exists():
        tuning = Tuning.from_json(root / "docs" / "synthetic" / "generator_config_v4.json")
        generate(SYNTH, n_people=80, days=14, seed=42, workers=7, tuning=tuning)
    real = day_table(TRAIN)
    synth = (
        day_table(SYNTH)
        .sort(["id", "day"])
        .filter(pl.col("day").rank("ordinal").over("id") > 1)
    )
    real_ids = real.group_by("id").len().filter(pl.col("len") >= MIN_DAYS)["id"].to_list()
    synth_ids = synth.group_by("id").len().filter(pl.col("len") >= MIN_DAYS)["id"].to_list()
    real_by = _matrix(real, [str(i) for i in real_ids])
    synth_by = _matrix(synth, [str(i) for i in synth_ids])
    real_parts = variance_parts(real_by)
    synth_parts = variance_parts(synth_by)
    compared = {name: spread_row(real_parts[name], synth_parts[name]) for name in FEATURES}

    scale = within_scale(real_by)
    real_pack = {f"rms_{rms}": packing(person_means(real_by), scale, rms) for rms in (0.5, 1.0)}
    synth_pack = {f"rms_{rms}": packing(person_means(synth_by), scale, rms) for rms in (0.5, 1.0)}
    # Glucose only, so missing pump logs do not decide who counts as a new user.
    g_idx = list(range(len(GLUCOSE)))
    real_pack_g = {f"rms_{rms}": packing(person_means(real_by)[:, g_idx], scale[g_idx], rms) for rms in (0.5, 1.0)}
    synth_pack_g = {f"rms_{rms}": packing(person_means(synth_by)[:, g_idx], scale[g_idx], rms) for rms in (0.5, 1.0)}

    ratios = np.array([compared[name]["between_sd_ratio"] for name in GLUCOSE], dtype=float)
    width_ratios = np.array([compared[name]["p10_p90_width_ratio"] for name in GLUCOSE], dtype=float)
    within_ratios = np.array([compared[name]["within_sd_ratio"] for name in GLUCOSE], dtype=float)
    train_rows = int(pl.scan_parquet(TRAIN).select(pl.len()).collect().item())
    synth_rows_full = 180 * 14 * 288
    # Distinct real users at the resolution where a synthetic neighbour still counts as new,
    # divided into the synthetic packing. If the 80-person draw already collapses, that
    # packing is the generator's ceiling at this resolution.
    report = {
        "train_rows": train_rows,
        "train_people_with_14_days": len(real_by),
        "train_valid_days": int(real.height),
        "synthetic_people": len(synth_by),
        "synthetic_days_each": 14,
        "seconds": round(time.perf_counter() - began, 1),
        "glucose_between_sd_ratio_median": float(np.median(ratios)),
        "glucose_between_sd_ratio_mean": float(np.mean(ratios)),
        "glucose_p10_p90_width_ratio_median": float(np.median(width_ratios)),
        "glucose_within_sd_ratio_median": float(np.median(within_ratios)),
        "real_daily_mean_lag1_median": lag1(real),
        "synth_daily_mean_lag1_median": lag1(synth),
        "real_block_drift": block_drift(real_by, real_parts["mean_g"]["within_sd_median"]),
        "synth_block_drift": block_drift(synth_by, real_parts["mean_g"]["within_sd_median"]),
        "packing_all_features": {"real": real_pack, "synthetic": synth_pack, "scale": "real within-person day SD"},
        "packing_glucose": {"real": real_pack_g, "synthetic": synth_pack_g},
        "features": compared,
        "useful_synthetic_rows_14d_180users": synth_rows_full,
        "useful_synthetic_rows_as_percent_of_train": 100.0 * synth_rows_full / train_rows,
    }
    out = root / "docs" / "synthetic" / "VARIABILITY_VS_TRAIN.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: report[k] for k in report if k != "features"}, indent=1))
    for name in FEATURES:
        row = compared[name]
        print(
            f"{name}: between {row['between_sd_ratio']:.2f}  width {row['p10_p90_width_ratio']:.2f}  "
            f"within {row['within_sd_ratio']:.2f}  "
            f"real {row['real_p10']:.1f}/{row['real_median']:.1f}/{row['real_p90']:.1f}  "
            f"synth {row['synth_p10']:.1f}/{row['synth_median']:.1f}/{row['synth_p90']:.1f}",
            flush=True,
        )
    if SYNTH.exists():
        SYNTH.unlink()
    meta = SYNTH.with_suffix(".meta.json")
    if meta.exists():
        meta.unlink()


if __name__ == "__main__":
    main()
