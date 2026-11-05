"""Generate, score, and report a synthetic glucose cohort.

The six commands are ``generate``, ``realism``, ``tune``, ``features``,
``lowdata-manifest`` and ``report``. Reports land in ``docs/synthetic`` unless
an output directory is passed.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np
import polars as pl

from common.manifest import (
    compute_hash,
    load_manifest,
    resolve_manifest_path,
    subjects_with_role,
)
from common.paths import DEFAULT_METABONET_TRAIN
from common.data.metabonet import to_canonical_frame
from synthetic.generators.registry import DEFAULT_GENERATOR, get_generator
from synthetic.realism import compare, person_metrics, render_markdown

if TYPE_CHECKING:
    from synthetic.generators.uva_padova import Tuning

DEFAULT_MANIFEST = "docs/metabonet/results/manifest_v1.json"
DEFAULT_TRAIN = DEFAULT_METABONET_TRAIN
DEFAULT_REAL_PEOPLE = 150
DEFAULT_SEED = 42
#: Leave two cores for the OS and the parent process. On an 8-core machine this is 6.
DEFAULT_WORKERS = max(1, (os.cpu_count() or 2) - 2)
_VALUE_COLUMNS = ("glucose", "basal", "bolus", "carbs")


def repo_root() -> Path:
    """Directory that contains ``pyproject.toml``."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise FileNotFoundError("pyproject.toml not found above synthetic")


def default_results_dir() -> Path:
    """Where realism, tuning and smoke reports are written."""
    return repo_root() / "docs" / "synthetic"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def canonical_frame(path: Path, ids: Sequence[str] | None) -> pl.DataFrame:
    """MetaboNet parquet on the 5-minute grid. ``ids`` of ``None`` keeps every person."""
    return to_canonical_frame(
        path,
        keep_user_ids=list(ids) if ids is not None else None,
        holdout_fraction=None,
        unique_id_choice="sequence_id",
    )


def people_with_role(manifest_path: str | Path, role: str, n: int, seed: int) -> list[str]:
    """Up to ``n`` subject ids of ``role``, drawn from a sorted list so the seed is stable."""
    ids = sorted(subjects_with_role(load_manifest(resolve_manifest_path(manifest_path)), role))
    if n < len(ids):
        rng = np.random.default_rng(seed)
        ids = sorted(str(x) for x in rng.choice(np.array(ids, dtype=object), size=n, replace=False))
    return ids


def person_arrays(frame: pl.DataFrame) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Glucose, basal, bolus and carbs for each person, in file order."""
    if frame.is_empty():
        return []
    narrow = frame.select("user_id", "glucose", "basal", "bolus", "carbs")
    rows: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for _key, part in narrow.group_by("user_id", maintain_order=True):
        rows.append((
            part["glucose"].to_numpy().astype(float),
            part["basal"].to_numpy().astype(float),
            part["bolus"].to_numpy().astype(float),
            part["carbs"].to_numpy().astype(float),
        ))
    return rows


def metrics_of(path: Path, ids: Sequence[str] | None) -> list[dict[str, float]]:
    """Per-person summaries. People with under a day of readings are left out."""
    return [m for m in (person_metrics(*arr) for arr in person_arrays(canonical_frame(path, ids))) if m]


def metrics_from_cohort(frame: pl.DataFrame) -> list[dict[str, float]]:
    """Summaries of a just-simulated cohort, equal to reading its parquet back through the adapter.

    Basal in the frame is U per 5 minutes. The gate sees U/h, so this multiplies by 12 and casts
    to float32 before the same per-person summary the realism command uses.
    """
    if frame.is_empty():
        return []
    ordered = frame.select(
        (pl.col("source_file").fill_null("unknown") + pl.lit(":") + pl.col("id").cast(pl.Utf8)).alias("user_id"),
        pl.col("date").alias("ds"),
        pl.col("CGM").cast(pl.Float32).alias("glucose"),
        (pl.col("basal") * 12.0).cast(pl.Float32).alias("basal"),
        pl.col("bolus").cast(pl.Float32).clip(lower_bound=0.0).alias("bolus"),
        pl.col("carbs").cast(pl.Float32).alias("carbs"),
    ).sort(["user_id", "ds"])
    found: list[dict[str, float]] = []
    for _key, part in ordered.group_by("user_id", maintain_order=True):
        metrics = person_metrics(
            part["glucose"].to_numpy().astype(float),
            part["basal"].to_numpy().astype(float),
            part["bolus"].to_numpy().astype(float),
            part["carbs"].to_numpy().astype(float),
        )
        if metrics:
            found.append(metrics)
    return found


def cohort_distance(rows: Sequence[Mapping[str, Any]]) -> float:
    """How far a cohort is from the real people, in units of the real 10th-to-90th percentile width.

    Each metric contributes the distance of its median plus a quarter of the distance of its two
    outer percentiles, so a cohort that hits the medians with the wrong spread still scores badly.
    The gate metrics weigh twice what the context metrics do.
    """
    total, weight = 0.0, 0.0
    enough = min(30, max((int(r["real_n"]) for r in rows), default=0) // 2)
    for row in rows:
        if int(row["real_n"]) < max(enough, 1):
            continue
        width = max(float(row["real_p90"]) - float(row["real_p10"]), 1e-6)
        median = float(row["synthetic_median"])
        if not np.isfinite(median):
            term = 3.0
        else:
            term = (
                abs(median - float(row["real_median"]))
                + 0.25 * (
                    abs(float(row["synthetic_p10"]) - float(row["real_p10"]))
                    + abs(float(row["synthetic_p90"]) - float(row["real_p90"]))
                )
            ) / width
        w = 1.0 if row["key"] else 0.5
        total += w * min(term, 5.0)
        weight += w
    return float(total / weight) if weight else float("inf")


def perturb_tuning(
    tuning: Tuning, rng: np.random.Generator, scale: float = 1.0,
) -> tuple[Tuning, list[str]]:
    """Compatibility wrapper for the current UVA/Padova tuning search."""
    return get_generator(DEFAULT_GENERATOR).perturb(tuning, rng, scale)


def _fill_glucose_and_basal(
    glucose: np.ndarray, basal: np.ndarray, segments: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Forward-fill then back-fill inside each segment. Basal that is still empty becomes 0."""
    filled = pl.DataFrame({"seg": segments, "glucose": glucose, "basal": basal}).with_columns(
        pl.col("glucose").fill_nan(None).forward_fill().backward_fill().over("seg"),
        pl.col("basal").fill_nan(None).forward_fill().backward_fill().over("seg").fill_null(0.0),
    )
    return (
        filled["glucose"].cast(pl.Float64).fill_null(float("nan")).to_numpy(),
        filled["basal"].cast(pl.Float64).fill_null(0.0).to_numpy(),
    )


def gap_free_segments(
    frame: pl.DataFrame,
) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Each gap-free series on a 5-minute grid: user, glucose, observed mask, basal, bolus, carbs.

    Glucose and basal are filled across holes. Bolus and carbs stay 0 where nothing was logged.
    ``observed`` marks slots that held a real glucose reading before the fill.
    """
    if frame.is_empty():
        return []
    users: list[str] = []
    observed_parts: list[np.ndarray] = []
    clocks: list[int] = []
    grids = {name: [] for name in _VALUE_COLUMNS}
    for _key, seg in frame.select("unique_id", "user_id", "ds", *_VALUE_COLUMNS).group_by(
        "unique_id", maintain_order=True,
    ):
        seg = seg.sort("ds")
        minutes = seg["ds"].to_numpy().astype("datetime64[m]").astype(np.int64)
        slot = ((minutes - minutes[0]) // 5).astype(np.int64)
        n = int(slot[-1]) + 1
        users.append(str(seg["user_id"][0]))
        clocks.append(n)
        for name in _VALUE_COLUMNS:
            column = np.full(n, np.nan)
            column[slot] = seg[name].to_numpy().astype(float)
            grids[name].append(column)
        observed_parts.append(np.isfinite(grids["glucose"][-1]))
    segments = np.concatenate([np.full(n, i, dtype=np.int32) for i, n in enumerate(clocks)])
    glucose, basal = _fill_glucose_and_basal(
        np.concatenate(grids["glucose"]), np.concatenate(grids["basal"]), segments,
    )
    bolus = np.nan_to_num(np.concatenate(grids["bolus"]))
    carbs = np.nan_to_num(np.concatenate(grids["carbs"]))
    out: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    offset = 0
    for i, n in enumerate(clocks):
        stop = offset + n
        out.append((
            users[i],
            glucose[offset:stop],
            observed_parts[i],
            basal[offset:stop],
            bolus[offset:stop],
            carbs[offset:stop],
        ))
        offset = stop
    return out


def best_epoch_row(path: Path) -> dict[str, Any]:
    """The epoch with the lowest ``val_mard``. Ties keep the earlier row."""
    table = (
        pl.read_csv(path)
        .with_row_index("_i")
        .with_columns(pl.col("val_mard").cast(pl.Float64, strict=False))
        .filter(pl.col("val_mard").is_not_null() & pl.col("val_mard").is_finite())
        .sort("_i")
    )
    if table.is_empty():
        raise ValueError(f"{path} has no val_mard rows")
    best = table.sort(["val_mard", "_i"]).row(0, named=True)

    def at(index: int) -> float:
        if table.height <= index:
            return float("nan")
        return float(table["val_mard"][index])

    return {
        "run": str(path.parent),
        "epochs": table.height,
        "best_epoch": int(float(best["epoch"])),
        "val_mard": float(best["val_mard"]),
        "val_mard_60min": float(best["val_mard_60min"]),
        "val_mard_epoch1": at(0),
        "val_mard_epoch2": at(1),
    }


def shrink_manifest(manifest: Mapping[str, Any], *, fraction: float, seed: int) -> dict[str, Any]:
    """A copy that keeps ``fraction`` of the fit people and every other role.

    The content hash is recomputed, so a trainer accepts the file as its own manifest.
    """
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    fit = sorted(str(e["subject_id"]) for e in manifest["subjects"] if e["role"] == "fit")
    if not fit:
        raise ValueError("manifest has no fit subjects")
    keep_n = max(1, int(round(len(fit) * fraction)))
    rng = np.random.default_rng(seed)
    kept = {str(x) for x in rng.choice(np.array(fit, dtype=object), size=keep_n, replace=False)}
    subjects = [e for e in manifest["subjects"] if e["role"] != "fit" or e["subject_id"] in kept]
    derived = {**manifest, "subjects": subjects}
    derived["totals"] = {**manifest["totals"], "subjects": len(subjects), "fit": keep_n}
    derived["low_data"] = {
        "derived_from_content_hash": manifest["content_hash"],
        "fit_fraction": fraction,
        "fit_people_kept": keep_n,
        "of": len(fit),
        "subset_seed": seed,
        "note": "per-cohort counts under `cohorts` are those of the full manifest",
    }
    derived["content_hash"] = compute_hash(derived)
    return derived


def _real_metrics(train: Path, manifest: str | Path, real_people: int, seed: int) -> list[dict[str, float]]:
    return metrics_of(train, people_with_role(manifest, "fit", real_people, seed))


def generate_cohort(
    out: Path,
    *,
    people: int,
    days: int,
    seed: int,
    workers: int,
    config: Path | None,
    generator: str = DEFAULT_GENERATOR,
) -> int:
    """Simulate people and write a canonical cohort parquet plus metadata."""
    backend = get_generator(generator)
    tuning = backend.load_config(config)
    meta = backend.generate(
        out, n_people=people, days=days, seed=seed, workers=workers, tuning=tuning,
    )
    print(
        f"wrote {out} | {meta['n_people']} people x {meta['days']} days | {meta['rows']:,} rows | "
        f"{meta['seconds']} s | sha256 {meta['parquet_sha256'][:16]}"
    )
    return 0


def realism(
    *,
    synthetic: Path,
    tag: str,
    train: Path,
    manifest: str | Path,
    real_people: int,
    seed: int,
    out_dir: Path,
) -> int:
    """Write the realism gate. Returns 0 when it passes and 3 when it does not."""
    began = time.time()
    real = _real_metrics(train, manifest, real_people, seed)
    syn = metrics_of(synthetic, None)
    rows, passed = compare(real, syn)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = out_dir / f"REALISM_{tag}"
    header = (
        f"# Realism check `{tag}`\n\nSynthetic file `{synthetic}` (sha256 `{sha256_file(synthetic)[:16]}`), "
        f"{len(syn)} people, against {len(real)} real people sampled from the manifest's `fit` role "
        f"(seed {seed}). Computed {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} in "
        f"{time.time() - began:.0f} s.\n\n"
    )
    text = header + render_markdown(rows, passed) + "\n"
    prefix.with_suffix(".md").write_text(text, encoding="utf-8")
    prefix.with_suffix(".json").write_text(
        json.dumps({"passed": passed, "rows": rows}, indent=1), encoding="utf-8",
    )
    print(render_markdown(rows, passed))
    return 0 if passed else 3


def tune(
    *,
    tag: str,
    config: Path | None,
    trials: int,
    people: int,
    days: int,
    workers: int,
    train: Path,
    manifest: str | Path,
    real_people: int,
    seed: int,
    out_dir: Path,
    generator: str = DEFAULT_GENERATOR,
) -> int:
    """Hill-climb behaviour knobs so a small cohort's summaries match real people."""
    from multiprocessing import Pool

    backend = get_generator(generator)
    began = time.time()
    real = _real_metrics(train, manifest, real_people, seed)
    print(f"real reference: {len(real)} people ({time.time() - began:.0f} s)", flush=True)
    rng = np.random.default_rng(seed)
    best_t = backend.load_config(config)
    best_score, best_rows = float("inf"), []
    trials_log: list[dict[str, Any]] = []

    def search(pool: Any) -> None:
        nonlocal best_t, best_score, best_rows
        for trial in range(trials):
            scale = 1.0 - 0.6 * trial / max(trials - 1, 1)
            cand, moved = (best_t, ["start"]) if trial == 0 else backend.perturb(best_t, rng, scale)
            frame, _people = backend.simulate_cohort(
                n_people=people, days=days, seed=seed, workers=workers, tuning=cand, pool=pool,
            )
            rows, passed = compare(real, metrics_from_cohort(frame))
            score = cohort_distance(rows)
            kept = score < best_score
            trials_log.append({
                "trial": trial, "moved": moved, "distance": score, "passed": passed, "kept": kept,
                "failing": [r["metric"] for r in rows if r["key"] and not r["inside"]],
            })
            mark = "passed" if passed else "not passed"
            print(
                f"trial {trial:2d} step {scale:.2f} moved {','.join(moved):50s} distance {score:.3f} "
                f"gate {mark}{'  <- best' if kept else ''} ({time.time() - began:.0f} s)",
                flush=True,
            )
            if kept:
                best_t, best_score, best_rows = cand, score, rows

    if workers > 1:
        with Pool(workers, initializer=backend.preload) as pool:
            search(pool)
    else:
        search(None)
    out_dir.mkdir(parents=True, exist_ok=True)
    tuned = out_dir / f"generator_config_{tag}.json"
    tuned.write_text(json.dumps(best_t.to_json(), indent=1), encoding="utf-8")
    log = out_dir / f"TUNING_{tag}.json"
    log.write_text(json.dumps({
        "best_distance": best_score,
        "trials": trials_log,
        "rows": best_rows,
        "cohort": {"people": people, "days": days},
        "real_people": len(real),
    }, indent=1), encoding="utf-8")
    print(f"best distance {best_score:.3f}; wrote {tuned} and {log}")
    return 0


def _origin_tables(
    frame: pl.DataFrame, stride: int,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray] | None:
    from synthetic.physio_features import feature_sets, origin_table

    xs: dict[str, list[np.ndarray]] = {"raw": [], "model": [], "projection": []}
    ys: list[np.ndarray] = []
    g0s: list[np.ndarray] = []
    users: list[str] = []
    for user, glucose, observed, basal, bolus, carbs in gap_free_segments(frame):
        table = origin_table(glucose, observed, basal, bolus, carbs, stride=stride)
        if table is None:
            continue
        for key, value in feature_sets(table).items():
            xs[key].append(value)
        ys.append(table["y"])
        g0s.append(table["g0"])
        users.extend([user] * len(table["y"]))
    if not ys:
        return None
    return (
        {key: np.concatenate(value) for key, value in xs.items()},
        np.concatenate(ys),
        np.concatenate(g0s),
        np.array(users),
    )


def _bootstrap_difference(
    per_person_a: np.ndarray, per_person_b: np.ndarray, draws: int, seed: int,
) -> tuple[float, float, float, float]:
    rng = np.random.default_rng(seed)
    diff = per_person_b - per_person_a
    boots = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(draws)])
    return float(diff.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), float((boots < 0).mean())


def features(
    *,
    tag: str,
    train: Path,
    manifest: str | Path,
    fit_people: int,
    new_people: int,
    stride: int,
    trees: int,
    threads: int,
    seed: int,
    out_dir: Path,
) -> int:
    """Fit trees on raw history and on raw history plus the model channels."""
    import lightgbm as lgb

    from common.manifest import apply_manifest
    from synthetic.physio_features import HORIZONS

    began = time.time()
    loaded = load_manifest(resolve_manifest_path(manifest))
    fit_ids = people_with_role(manifest, "fit", fit_people, seed)
    new_ids = people_with_role(manifest, "tune_new", new_people, seed)
    frame = canonical_frame(train, fit_ids + new_ids)
    frame = apply_manifest(frame, loaded, subject_column="user_id")
    train_frame = frame.filter(pl.col("split") == "fit")
    eval_frame = frame.filter(pl.col("split") == "tune_new")
    print(
        f"people: {len(fit_ids)} fit, {len(new_ids)} tune_new | "
        f"rows: {len(train_frame):,} train, {len(eval_frame):,} eval",
        flush=True,
    )
    trained = _origin_tables(train_frame, stride)
    evaluated = _origin_tables(eval_frame, stride)
    if trained is None or evaluated is None:
        print(
            "no forecast origins: every series is shorter than a day or has no real readings",
            file=sys.stderr,
        )
        return 1
    xtr, ytr, g0tr, _users = trained
    xev, yev, g0ev, uev = evaluated
    print(
        f"windows: {len(ytr):,} train, {len(yev):,} eval, "
        f"{xtr['projection'].shape[1]} features in the largest set",
        flush=True,
    )
    errors: dict[str, np.ndarray] = {}
    persistence = np.abs(yev - g0ev[:, None]) / yev * 100.0
    for variant in ("raw", "model", "projection"):
        err = np.zeros_like(yev, dtype=np.float64)
        for j, horizon in enumerate(HORIZONS):
            reg = lgb.LGBMRegressor(
                objective="l1", n_estimators=trees, learning_rate=0.05, num_leaves=63,
                min_child_samples=100,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                n_jobs=threads, random_state=seed, verbose=-1,
            )
            reg.fit(xtr[variant], ytr[:, j] - g0tr, sample_weight=1.0 / ytr[:, j])
            pred = g0ev + reg.predict(xev[variant])
            err[:, j] = np.abs(yev[:, j] - pred) / yev[:, j] * 100.0
            print(f"  {variant:10s} {horizon * 5:3d} min: MARD {err[:, j].mean():.3f} ({time.time() - began:.0f} s)", flush=True)
        errors[variant] = err

    people = np.unique(uev)
    index = {person: i for i, person in enumerate(people)}
    codes = np.array([index[user] for user in uev])

    def per_person(err: np.ndarray) -> np.ndarray:
        mean_over_horizons = err.mean(axis=1)
        return np.bincount(codes, weights=mean_over_horizons, minlength=len(people)) / np.bincount(codes, minlength=len(people))

    base = per_person(errors["raw"])
    lines = [
        f"# Feature benefit check `{tag}`",
        "",
        f"{len(people)} new people (`tune_new`, {len(yev):,} forecast origins at stride {stride}); trees fitted on "
        f"{len(fit_ids)} `fit` people ({len(ytr):,} origins). LightGBM, {trees} trees, objective L1 on the change from "
        "the current glucose, weighted by 1/glucose so it minimises MARD; one seed, so a difference under about 0.03 "
        "MARD is not a result. Every figure is a MARD in per cent.",
        "",
        "| features | 30 min | 60 min | 90 min | 120 min | mean | mean minus raw (95% CI over people) | share of bootstrap draws below zero |",
        "|---|---|---|---|---|---|---|---|",
        "| persistence (current glucose carried forward) | "
        + " | ".join(f"{persistence[:, j].mean():.2f}" for j in range(4))
        + f" | {persistence.mean():.2f} | | |",
    ]
    summary: dict[str, Any] = {
        "people": int(len(people)),
        "windows_eval": int(len(yev)),
        "windows_train": int(len(ytr)),
        "variants": {},
    }
    labels = (
        ("raw", "raw history"),
        ("model", "raw + model channels (past-aligned)"),
        ("projection", "raw + model channels + projected effect of logged doses"),
    )
    for variant, label in labels:
        err = errors[variant]
        mean_diff, lo, hi, below = _bootstrap_difference(base, per_person(err), 2000, seed)
        tail = "" if variant == "raw" else f"{mean_diff:+.3f} ({lo:+.3f}, {hi:+.3f})"
        share = "" if variant == "raw" else f"{below:.3f}"
        lines.append(
            f"| {label} | " + " | ".join(f"{err[:, j].mean():.2f}" for j in range(4))
            + f" | {err.mean():.2f} | {tail} | {share} |"
        )
        summary["variants"][variant] = {
            "mard_by_horizon": [float(err[:, j].mean()) for j in range(4)],
            "mard_mean": float(err.mean()),
            "diff_vs_raw": None if variant == "raw" else {"mean": mean_diff, "ci95": [lo, hi], "share_below_zero": below},
        }
    lines += ["", f"Computed in {time.time() - began:.0f} s on {threads} threads; manifest hash `{loaded['content_hash']}`."]
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = out_dir / f"FEATURES_{tag}"
    prefix.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    prefix.with_suffix(".json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("\n".join(lines))
    return 0


def lowdata_manifest(*, manifest: str | Path, fraction: float, seed: int, out: Path) -> int:
    """Write a manifest that keeps only a fraction of the fit people."""
    derived = shrink_manifest(load_manifest(resolve_manifest_path(manifest)), fraction=fraction, seed=seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(derived, indent=2), encoding="utf-8")
    kept = derived["low_data"]["fit_people_kept"]
    total = derived["low_data"]["of"]
    print(f"wrote {out}: {kept} of {total} fit people (seed {seed}), hash {derived['content_hash']}")
    return 0


def _arm_rows(runs: Path, arms: Sequence[str], baseline: str) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    for entry in arms:
        arm, _, base_name = entry.partition(":")
        candidates = sorted(runs.glob(f"{arm}/**/epoch_metrics.csv"), key=lambda path: path.stat().st_mtime)
        row: dict[str, Any] = {"arm": arm, "baseline": base_name or baseline}
        if candidates:
            row.update(best_epoch_row(candidates[-1]))
        else:
            row["missing"] = True
        rows.append(row)
    by_name = {row["arm"]: row for row in rows if not row.get("missing")}
    return rows, by_name


def report(*, tag: str, runs: Path, arms: Sequence[str], baseline: str, out_dir: Path) -> int:
    """Read per-epoch validation files into one table."""
    rows, by_name = _arm_rows(runs, arms, baseline)
    lines = [
        f"# Smoke arms `{tag}`: validation on the screen's tuning people",
        "",
        "Per-epoch numbers from each run's own `epoch_metrics.csv`, at the epoch with the lowest mean MARD over the "
        "run's forecast steps. A run with the default head forecasts 12 steps (5 to 60 minutes); `val MARD, 60 min` is "
        "the board's horizon. These are validation numbers on the manifest's `tune_known` and `tune_new` people, never "
        "test scores. A difference under about 0.03 is not a result. The epoch-1 and epoch-2 columns show how fast an "
        "arm learns, which a pretrained start can change even when the final number does not.",
        "",
        "| arm | epochs run | best epoch | val MARD | val MARD, 60 min | epoch 1 | epoch 2 | control | difference from control |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    diffs: dict[str, list[float]] = {}
    for row in rows:
        if row.get("missing"):
            lines.append(f"| {row['arm']} | no run found under {runs} | | | | | | | |")
            continue
        base = by_name.get(str(row["baseline"]))
        diff = ""
        if base is not None and base is not row:
            delta = float(row["val_mard"]) - float(base["val_mard"])
            diff = f"{delta:+.3f}"
            diffs.setdefault(str(row["baseline"]), []).append(delta)
        control = str(row["baseline"]) if diff else ""
        lines.append(
            f"| {row['arm']} | {row['epochs']} | {row['best_epoch']} | {row['val_mard']:.3f} | "
            f"{row['val_mard_60min']:.3f} | {row['val_mard_epoch1']:.3f} | {row['val_mard_epoch2']:.3f} | "
            f"{control} | {diff} |"
        )
    all_diffs = [delta for values in diffs.values() for delta in values]
    if len(all_diffs) > 1:
        favour = sum(delta < 0 for delta in all_diffs)
        lines += [
            "",
            f"Across the {len(all_diffs)} paired comparisons above, the mean difference is {np.mean(all_diffs):+.3f} "
            f"and {favour} of {len(all_diffs)} favour the arm over its control (negative is better).",
        ]
    out_dir.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    (out_dir / f"SMOKE_{tag}.md").write_text(text, encoding="utf-8")
    (out_dir / f"SMOKE_{tag}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("\n".join(lines))
    return 0
