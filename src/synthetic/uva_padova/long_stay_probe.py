"""Score a long-stay cohort against the variability bars in docs/synthetic/LONG_STAY.md.

Simulates a small cohort from a tuning file and prints within-person spread, day-to-day
correlation, the realism gate against the stored v4 real bands, and, when the stay is
long enough, the saturation curve. It does not write a training parquet unless ``--parquet``
is set.
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import typer

from synthetic.generators.uva_padova import Tuning, cold_from_doy, day_numbers, simulate_cohort
from synthetic.realism import KEY_METRICS, person_metrics

app = typer.Typer(add_completion=False)
ROOT = Path(__file__).resolve().parents[3]
REALISM_V4 = ROOT / "docs" / "synthetic" / "REALISM_v4.json"
STEPS = 288
MIN_READINGS = 200
#: Bars from LONG_STAY.md and the measured real cohort in VARIABILITY_VS_TRAIN.json.
REAL_WITHIN_MEAN = 20.91056377681894
REAL_BETWEEN_MEAN = 21.013042901892714
REAL_WITHIN_TAR = 7.349580725893415
HOLD_FLOOR = 1.25


def day_frame(frame: pl.DataFrame) -> pl.DataFrame:
    """One row per person-day that still has enough sensor readings to stand for a day."""
    glucose = pl.col("CGM")
    seen = glucose.filter(glucose.is_not_nan() & glucose.is_not_null())
    return (
        frame.with_columns(pl.col("date").dt.truncate("1d").alias("day"))
        .group_by(["id", "day"], maintain_order=True)
        .agg(
            seen.mean().alias("mean_g"),
            seen.len().alias("n_cgm"),
            (glucose.filter(glucose.is_not_nan() & glucose.is_not_null()) < 70).mean().alias("tbr70"),
            (glucose.filter(glucose.is_not_nan() & glucose.is_not_null()) > 250).mean().alias("tar250"),
        )
        .filter((pl.col("n_cgm") >= MIN_READINGS) & pl.col("mean_g").is_between(40, 400))
        .with_columns(
            (pl.col("tbr70") * 100).alias("tbr70"),
            (pl.col("tar250") * 100).alias("tar250"),
        )
        .sort(["id", "day"])
    )


def _lag(values: np.ndarray, lag: int) -> float:
    if len(values) <= lag + 2:
        return float("nan")
    centered = values - float(np.mean(values))
    var = float(np.dot(centered, centered))
    if var <= 0.0:
        return float("nan")
    return float(np.dot(centered[:-lag], centered[lag:]) / var)


def _block_ratio(values: np.ndarray, block: int) -> float:
    if len(values) < block * 2:
        return float("nan")
    usable = len(values) // block * block
    blocks = values[:usable].reshape(-1, block).mean(axis=1)
    day_sd = float(np.std(values, ddof=1))
    if day_sd <= 0.0 or len(blocks) < 2:
        return float("nan")
    return float(np.std(blocks, ddof=1) / day_sd)


def spread(days: pl.DataFrame, loop_ids: set[str] | None = None) -> dict[str, Any]:
    """Between-person and within-person spread of the daily mean, plus the tails."""
    rows: list[dict[str, float]] = []
    for part in days.partition_by("id", maintain_order=True):
        if part.height < 8:
            continue
        mean_g = part["mean_g"].to_numpy().astype(float)
        tar = part["tar250"].to_numpy().astype(float)
        tbr = part["tbr70"].to_numpy().astype(float)
        rows.append({
            "mean_of_means": float(np.mean(mean_g)),
            "within_mean": float(np.std(mean_g, ddof=1)),
            "within_tar": float(np.std(tar, ddof=1)),
            "within_tbr": float(np.std(tbr, ddof=1)),
            "lag1": _lag(mean_g, 1),
            "lag7": _lag(mean_g, 7),
            "lag28": _lag(mean_g, 28),
            "block14": _block_ratio(mean_g, 14),
            "tbr_mean": float(np.mean(tbr)),
            "tar_mean": float(np.mean(tar)),
            "loop": 1.0 if loop_ids and str(part["id"][0]) in loop_ids else 0.0,
        })
    table = pl.DataFrame(rows) if rows else pl.DataFrame()
    if table.is_empty():
        return {"n_people": 0}

    def med(name: str) -> float:
        clean = table[name].drop_nans().drop_nulls()
        if clean.len() == 0:
            return float("nan")
        return float(clean.median())

    between = float(np.std(table["mean_of_means"].to_numpy(), ddof=1)) if table.height > 2 else float("nan")
    within = med("within_mean")
    return {
        "n_people": table.height,
        "between_sd": between,
        "between_vs_21": between / REAL_BETWEEN_MEAN,
        "within_sd": within,
        "within_vs_real": within / REAL_WITHIN_MEAN,
        "within_tar_sd": med("within_tar"),
        "within_tar_vs_real": med("within_tar") / REAL_WITHIN_TAR,
        "lag1": med("lag1"),
        "lag7": med("lag7"),
        "lag28": med("lag28"),
        "block14": med("block14"),
        "tbr_median": med("tbr_mean"),
        "tar_median": med("tar_mean"),
        "within_sd_loop": _group_median(table, "within_mean", 1.0),
        "within_sd_injections": _group_median(table, "within_mean", 0.0),
        "lag1_loop": _group_median(table, "lag1", 1.0),
        "lag1_injections": _group_median(table, "lag1", 0.0),
    }


def _group_median(table: pl.DataFrame, name: str, loop: float) -> float:
    clean = table.filter(pl.col("loop") == loop)[name].drop_nans().drop_nulls()
    if clean.len() == 0:
        return float("nan")
    return float(clean.median())


def _band(values: list[float]) -> tuple[float, float, float]:
    arr = np.array([v for v in values if np.isfinite(v)], dtype=float)
    if len(arr) == 0:
        return (float("nan"), float("nan"), float("nan"))
    return (float(np.percentile(arr, 10)), float(np.median(arr)), float(np.percentile(arr, 90)))


def gate_against_v4(frame: pl.DataFrame) -> dict[str, Any]:
    """Synthetic medians against the real 10th–90th band stored from the v4 realism check."""
    stored = json.loads(REALISM_V4.read_text(encoding="utf-8"))
    bands = {row["metric"]: row for row in stored["rows"]}
    metrics = []
    ordered = frame.sort(["id", "date"])
    for part in ordered.partition_by("id", maintain_order=True):
        row = person_metrics(
            part["CGM"].to_numpy().astype(float),
            part["basal"].to_numpy().astype(float) * 12.0,
            part["bolus"].to_numpy().astype(float),
            part["carbs"].to_numpy().astype(float),
        )
        if row:
            metrics.append(row)
    checked = []
    passed = True
    for name in KEY_METRICS:
        band = bands[name]
        lo, med, hi = _band([m.get(name, float("nan")) for m in metrics])
        inside = bool(np.isfinite(med) and band["real_p10"] <= med <= band["real_p90"])
        if not inside:
            passed = False
        checked.append({
            "metric": name,
            "synthetic_p10": lo,
            "synthetic_median": med,
            "synthetic_p90": hi,
            "real_p10": band["real_p10"],
            "real_p90": band["real_p90"],
            "inside": inside,
        })
    return {"passed": passed, "n_people": len(metrics), "metrics": checked}


def _energy(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    both = np.vstack([a, b])
    sd = both.std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    za = (a - both.mean(axis=0)) / sd
    zb = (b - both.mean(axis=0)) / sd

    def mean_norm(x: np.ndarray, y: np.ndarray) -> float:
        total = 0.0
        count = 0
        for i in range(0, len(x), 32):
            block = x[i : i + 32]
            dist = np.linalg.norm(block[:, None, :] - y[None, :, :], axis=2)
            total += float(dist.sum())
            count += dist.size
        return total / count

    return float(2.0 * mean_norm(za, zb) - mean_norm(za, za) - mean_norm(zb, zb))


def _day_matrix(part: pl.DataFrame, columns: tuple[str, ...] = ("mean_g", "tbr70", "tar250")) -> np.ndarray:
    return part.select(list(columns)).to_numpy().astype(float)


def _fill_columns(features: np.ndarray) -> np.ndarray:
    out = features.copy()
    for col in range(out.shape[1]):
        values = out[:, col]
        finite = values[np.isfinite(values)]
        fill = float(np.median(finite)) if len(finite) else 0.0
        values[~np.isfinite(values)] = fill
        out[:, col] = values
    return out


def _floor(features: np.ndarray, holdout: int, draws: int = 6) -> float:
    n = len(features)
    if n < holdout * 2:
        return float("nan")
    rng = np.random.default_rng(0)
    floors = []
    for _ in range(draws):
        perm = rng.permutation(n)
        floors.append(_energy(features[perm[:holdout]], features[perm[holdout : 2 * holdout]]))
    return float(np.median(floors))


def _curve(
    features: np.ndarray, lengths: tuple[int, ...], holdout: int = 14,
) -> tuple[list[dict[str, float]], float]:
    """Energy-distance ratios from a prefix to the tail, and the same-sample floor."""
    n = len(features)
    floor = _floor(features, holdout)
    if not np.isfinite(floor) or floor <= 0.0:
        return [], floor
    rows = []
    for length in lengths:
        if length > n - holdout:
            break
        rows.append({"days": length, "ratio_to_floor": _energy(features[:length], features[-holdout:]) / floor})
    return rows, floor


def saturation(days: pl.DataFrame, holdout: int = 14, lengths: tuple[int, ...] | None = None) -> dict[str, Any]:
    """Median energy-distance ratio from the first n days to a held-out tail."""
    lengths = lengths or (14, 30, 45, 60, 90, 120, 150)
    curves: list[dict[str, float]] = []
    for part in days.partition_by("id", maintain_order=True):
        features = _day_matrix(part)
        for row in _curve(features, lengths, holdout)[0]:
            curves.append(row)
    if not curves:
        return {"n_people": 0, "curve": []}
    table = pl.DataFrame(curves)
    summarized = []
    useful = None
    for length in lengths:
        chunk = table.filter(pl.col("days") == length)
        if chunk.is_empty():
            continue
        ratio = float(chunk["ratio"].median()) if "ratio" in chunk.columns else float(chunk["ratio_to_floor"].median())
        summarized.append({"days": length, "ratio_to_floor": ratio, "n_people": chunk.height})
        if useful is None and length >= 30 and ratio <= HOLD_FLOOR:
            useful = length
    return {"useful_days": useful, "curve": summarized}


SEASON_COLUMNS = ("mean_g", "tbr70", "tar250", "carbs", "breakfast_hour", "rise_hour")
WINTER_LENGTHS = (14, 30, 45, 60, 90, 120, 150)


def _median(values: list[float] | np.ndarray) -> float:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if len(array) == 0:
        return float("nan")
    return float(np.median(array))


def _episode_starts(mask: np.ndarray) -> np.ndarray:
    starts = np.zeros(len(mask), dtype=bool)
    if len(mask) == 0:
        return starts
    starts[0] = bool(mask[0])
    if len(mask) > 1:
        starts[1:] = mask[1:] & ~mask[:-1]
    return starts


def calendar_days(frame: pl.DataFrame) -> pl.DataFrame:
    """One row per person-day, with the clock of breakfast and of the morning rise."""
    rows: list[dict[str, Any]] = []
    ordered = frame.sort(["id", "date"])
    for part in ordered.partition_by("id", maintain_order=True):
        ident = str(part["id"][0])
        dates = part["date"].to_numpy()
        glucose = part["CGM"].to_numpy().astype(float)
        carbs = part["carbs"].to_numpy().astype(float)
        minutes = dates.astype("datetime64[m]").astype(np.int64)
        day_key = dates.astype("datetime64[D]")
        day_int = day_key.astype(np.int64)
        bounds = np.concatenate([[0], np.flatnonzero(np.diff(day_int)) + 1, [len(day_int)]])
        for left, right in zip(bounds[:-1], bounds[1:]):
            seen = glucose[left:right]
            seen = seen[np.isfinite(seen)]
            if len(seen) < MIN_READINGS:
                continue
            frac = (minutes[left:right] // 60) % 24 + (minutes[left:right] % 60) / 60.0
            morning = (frac >= 4.0) & (frac < 11.0)
            meals = morning & (carbs[left:right] >= 5.0)
            breakfast = float(frac[np.flatnonzero(meals)[0]]) if bool(meals.any()) else float("nan")
            rise = float("nan")
            best = -1.0e9
            for local in np.flatnonzero(morning):
                index = int(left + local)
                later = int(np.searchsorted(minutes, minutes[index] + 30))
                if later >= len(minutes) or not np.isfinite(glucose[index]) or not np.isfinite(glucose[later]):
                    continue
                slope = float(glucose[later] - glucose[index])
                if slope > best:
                    best = slope
                    rise = float(frac[local])
            day = day_key[left]
            january = day.astype("datetime64[Y]").astype("datetime64[D]")
            doy = int((day - january) / np.timedelta64(1, "D")) + 1
            rows.append({
                "id": ident,
                "doy": doy,
                "cold": float(cold_from_doy(np.array(doy))),
                "mean_g": float(np.mean(seen)),
                "tbr70": float(np.mean(seen < 70) * 100.0),
                "tar250": float(np.mean(seen > 250) * 100.0),
                "carbs": float(np.nansum(carbs[left:right])),
                "breakfast_hour": breakfast,
                "rise_hour": rise,
            })
    if not rows:
        return pl.DataFrame()
    return pl.DataFrame(rows).sort(["id", "doy"])


def _pair_ratio(features: np.ndarray, other: np.ndarray, floor: float) -> float:
    if len(features) < 10 or len(other) < 10 or not np.isfinite(floor) or floor <= 0.0:
        return float("nan")
    return _energy(features, other) / floor


def _behavior(people: list[dict[str, Any]]) -> dict[str, float]:
    """Winter against summer rates, from the draws the simulator kept on each person."""
    illness_w: list[float] = []
    illness_s: list[float] = []
    bouts_w: list[float] = []
    bouts_s: list[float] = []
    bouts_w_out: list[float] = []
    bouts_s_out: list[float] = []
    outdoor = 0
    for person in people:
        if "illness_day" not in person or "start" not in person:
            continue
        start = datetime.fromisoformat(str(person["start"]))
        illness = np.asarray(person["illness_day"], dtype=bool)
        bouts = np.asarray(person.get("bout_day", []), dtype=float)
        if len(bouts) != len(illness):
            continue
        cold = np.asarray(cold_from_doy(day_numbers(start, len(illness))), dtype=float)
        winter = cold > 0.0
        summer = cold < 0.0
        starts = _episode_starts(illness)
        if int(winter.sum()) >= 20 and int(summer.sum()) >= 20:
            illness_w.append(float(starts[winter].sum()) / float(winter.sum()) * 30.0)
            illness_s.append(float(starts[summer].sum()) / float(summer.sum()) * 30.0)
            per_w = float(bouts[winter].sum()) / float(winter.sum()) * 7.0
            per_s = float(bouts[summer].sum()) / float(summer.sum()) * 7.0
            bouts_w.append(per_w)
            bouts_s.append(per_s)
            if person.get("outdoor"):
                outdoor += 1
                bouts_w_out.append(per_w)
                bouts_s_out.append(per_s)
    return {
        "outdoor_people": outdoor,
        "illness_per_30d_winter": _median(illness_w),
        "illness_per_30d_summer": _median(illness_s),
        "bouts_per_week_winter": _median(bouts_w),
        "bouts_per_week_summer": _median(bouts_s),
        "bouts_per_week_winter_outdoor": _median(bouts_w_out),
        "bouts_per_week_summer_outdoor": _median(bouts_s_out),
    }


def season_report(frame: pl.DataFrame, people: list[dict[str, Any]]) -> dict[str, Any]:
    """Within-winter saturation, and a winter month against a summer month.

    The prefix-to-tail curve on a stay that opens in January compares winter with summer, so it
    stays large after the within-winter cloud has already filled. Useful length is the within-winter
    curve. A year is still a new object when January and July clear that floor.
    """
    days = calendar_days(frame)
    if days.is_empty():
        return {"n_people": 0}
    per_person: list[dict[str, float]] = []
    winter_rows: list[dict[str, float]] = []
    carbs_w: list[float] = []
    carbs_s: list[float] = []
    breakfast_w: list[float] = []
    breakfast_s: list[float] = []
    rise_w: list[float] = []
    rise_s: list[float] = []
    mean_w: list[float] = []
    mean_s: list[float] = []
    for part in days.partition_by("id", maintain_order=True):
        features = _fill_columns(_day_matrix(part, SEASON_COLUMNS))
        floor = _floor(features, 14)
        cold = part["cold"].to_numpy().astype(float)
        doy = part["doy"].to_numpy().astype(int)
        winter = features[cold > 0.0]
        january = features[doy <= 31]
        july = features[(doy >= 182) & (doy <= 213)]
        per_person.append({
            "january_vs_july": _pair_ratio(january, july, floor),
            "winter_vs_summer_halves": _pair_ratio(winter, features[cold < 0.0], floor),
            "first_winter_vs_last": _pair_ratio(winter[:30], winter[-30:], _floor(winter, 14)),
        })
        curve, _winter_floor = _curve(winter, WINTER_LENGTHS, 14)
        for row in curve:
            winter_rows.append(row)
        carbs_w.append(float(np.mean(part.filter(pl.col("doy") <= 31)["carbs"].to_numpy())))
        carbs_s.append(float(np.mean(part.filter((pl.col("doy") >= 182) & (pl.col("doy") <= 213))["carbs"].to_numpy())))
        breakfast_w.append(_median(part.filter(pl.col("doy") <= 31)["breakfast_hour"].to_numpy()))
        breakfast_s.append(_median(part.filter((pl.col("doy") >= 182) & (pl.col("doy") <= 213))["breakfast_hour"].to_numpy()))
        rise_w.append(_median(part.filter(pl.col("doy") <= 31)["rise_hour"].to_numpy()))
        rise_s.append(_median(part.filter((pl.col("doy") >= 182) & (pl.col("doy") <= 213))["rise_hour"].to_numpy()))
        mean_w.append(float(np.mean(part.filter(pl.col("doy") <= 31)["mean_g"].to_numpy())))
        mean_s.append(float(np.mean(part.filter((pl.col("doy") >= 182) & (pl.col("doy") <= 213))["mean_g"].to_numpy())))
    winter_curve = []
    useful = None
    if winter_rows:
        table = pl.DataFrame(winter_rows)
        for length in WINTER_LENGTHS:
            chunk = table.filter(pl.col("days") == length)
            if chunk.is_empty():
                continue
            ratio = float(chunk["ratio_to_floor"].median())
            winter_curve.append({"winter_days": length, "ratio_to_floor": ratio, "n_people": chunk.height})
            if useful is None and length >= 30 and ratio <= HOLD_FLOOR:
                useful = length
    january_july = _median([row["january_vs_july"] for row in per_person])
    halves = _median([row["winter_vs_summer_halves"] for row in per_person])
    first_last = _median([row["first_winter_vs_last"] for row in per_person])
    still_open = useful is None and bool(winter_curve) and winter_curve[-1]["ratio_to_floor"] > HOLD_FLOOR
    return {
        "n_people": len(per_person),
        "january_vs_july_ratio": january_july,
        "winter_half_vs_summer_half_ratio": halves,
        "first_30_winter_days_vs_last_30_ratio": first_last,
        "within_winter_useful_days": useful,
        "within_winter_still_above_floor": still_open,
        "within_winter_curve": winter_curve,
        "contrast": {
            **_behavior(people),
            "carbs_january": _median(carbs_w),
            "carbs_july": _median(carbs_s),
            "breakfast_hour_january": _median(breakfast_w),
            "breakfast_hour_july": _median(breakfast_s),
            "rise_hour_january": _median(rise_w),
            "rise_hour_july": _median(rise_s),
            "mean_glucose_january": _median(mean_w),
            "mean_glucose_july": _median(mean_s),
        },
    }


@app.command()
def main(
    config: Path = ROOT / "docs" / "synthetic" / "generator_config_v5.json",
    people: int = 16,
    days: int = 30,
    seed: int = 7,
    workers: int = 6,
    parquet: Path | None = None,
    saturation_curve: bool = False,
    start_jitter_days: int = 365,
    out: Path | None = None,
) -> None:
    """Simulate ``people`` for ``days`` and print the long-stay scorecard.

    ``start_jitter_days`` 0 pins every person to 1 January so a year contains one shared winter
    and one shared summer. Stays of 180 days or more also report the within-winter curve.
    """
    tuning = Tuning.from_json(config)
    began = time.perf_counter()
    frame, cohort = simulate_cohort(
        n_people=people,
        days=days,
        seed=seed,
        workers=workers,
        tuning=tuning,
        start_jitter_days=start_jitter_days,
    )
    days_table = day_frame(frame)
    loop_ids = {str(person["id"]) for person in cohort if person.get("loop")}
    score = spread(days_table, loop_ids)
    gate = gate_against_v4(frame)
    report: dict[str, Any] = {
        "config": str(config.relative_to(ROOT)) if config.is_relative_to(ROOT) else str(config),
        "people": people,
        "days": days,
        "seed": seed,
        "rows": frame.height,
        "seconds": round(time.perf_counter() - began, 1),
        "spread": score,
        "gate_vs_v4_real_band": gate,
        "loop_people": int(sum(1 for person in cohort if person.get("loop"))),
    }
    if saturation_curve or days >= 180:
        lengths = (14, 30, 45, 60, 90, 120, 150, 180, 240, 300, 330)
        report["saturation"] = saturation(days_table, lengths=lengths)
    if days >= 180:
        report["season"] = season_report(frame, cohort)
    if parquet is not None:
        parquet.parent.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(parquet)
        report["parquet"] = str(parquet)
    out_path = out if out is not None else ROOT / "docs" / "synthetic" / "LONG_STAY_PROBE.json"
    out_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    summary = {"spread": score, "gate_passed": gate["passed"], "seconds": report["seconds"]}
    if "season" in report:
        summary["season"] = {
            "january_vs_july_ratio": report["season"].get("january_vs_july_ratio"),
            "within_winter_useful_days": report["season"].get("within_winter_useful_days"),
            "within_winter_still_above_floor": report["season"].get("within_winter_still_above_floor"),
            "first_30_winter_days_vs_last_30_ratio": report["season"].get("first_30_winter_days_vs_last_30_ratio"),
            "contrast": report["season"].get("contrast"),
        }
    print(json.dumps(summary, indent=1))
    failed = [row["metric"] for row in gate["metrics"] if not row["inside"]]
    if failed:
        print("outside the real band:", ", ".join(failed))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    app()
