"""Build once, then read identical complete forecast windows from Parquet.

Run with ``python -m metabonet.covariate_screen --help``. The build is CPU work;
on the cluster use slurm/build_covariate_screen.sbatch, not the login node.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from citras.metadata import (METADATA_COLUMNS, GROUPS, encode_metadata, fit_encoder,
                             metadata_at_origins, metadata_timeline)
from common.manifest import apply_manifest, load_manifest
from common.data.loading import impute_and_sort
from common.data.metabonet import to_canonical_frame

VERSION = 1
ROLES = ("fit", "tune_known", "tune_new")
CHANNELS = ("glucose", "basal", "bolus", "carbs")
REPO_SCREEN = Path("data/input/metabonet/covariate_screen_250k_48h_v1")
BUNDLE_FILES = (*[f"{r}.parquet" for r in ROLES], "eligible_counts.parquet",
                "metadata_coverage.parquet", "screen.json")


def allocate(capacities: np.ndarray, budget: int, weights: np.ndarray) -> np.ndarray:
    """Deterministic capped allocation; ties follow the caller's sorted order."""
    caps = np.asarray(capacities, dtype=np.int64)
    out = np.zeros_like(caps)
    left = min(int(budget), int(caps.sum()))
    while left:
        active = out < caps
        w = np.where(active, weights, 0.0)
        if not np.isfinite(w).all() or w.sum() <= 0:
            raise ValueError("allocation weights must be finite and positive for available groups")
        shares = left * w / w.sum()
        take = np.minimum(caps - out, np.floor(shares).astype(np.int64))
        if not take.any():
            order = np.argsort(-shares, kind="stable")
            take[order[:min(left, int(active.sum()))]] = 1
        out += take
        left -= int(take.sum())
    return out


def seed_for(seed: int, *keys: str) -> int:
    return int.from_bytes(hashlib.sha256(json.dumps([seed, *keys]).encode()).digest()[:8], "little")


def prepare_frame(frame: pl.DataFrame, manifest: dict, context: int,
                  horizon: int, stride: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    stamped = apply_manifest(frame, manifest, subject_column="user_id")
    stamped = stamped.filter(pl.col("split").is_in(ROLES)).sort(["unique_id", "ds"])
    # The original adapter tolerates 15-minute gaps. Cached windows require an
    # exact 5-minute grid, so their step 12 really is 60 minutes after the origin.
    stamped = stamped.with_columns(
        (pl.col("ds").diff().over(["unique_id", "split"]).dt.total_seconds()
         .fill_null(300) != 300).cast(pl.Int32).alias("_gap")
    ).with_columns(pl.col("_gap").cum_sum().over(["unique_id", "split"]).alias("_segment"))
    stamped = stamped.with_columns(
        (pl.col("unique_id") + pl.lit("/grid") + pl.col("_segment").cast(pl.String)
         + pl.lit("/") + pl.col("split")).alias("unique_id")
    ).drop("_gap", "_segment")
    # A segment with no glucose reading at all is not a forecasting example. It has to go
    # before capacity is counted, or `counts` offers origins the frame no longer holds.
    with_glucose = (
        stamped.group_by("unique_id")
        .agg(pl.col("glucose").is_not_null().any().alias("_any"))
        .filter(pl.col("_any"))["unique_id"]
    )
    if len(with_glucose) < stamped["unique_id"].n_unique():
        before = stamped["unique_id"].n_unique()
        stamped = stamped.filter(pl.col("unique_id").is_in(with_glucose.implode()))
        print(
            f"  dropped {before - len(with_glucose):,} of {before:,} segments with no glucose "
            f"reading at all; the shared imputer's 0.0 fallback would have written them into "
            f"the bundle as windows whose entire target span reads zero"
        )
    counts = stamped.group_by("split", "study_group", "user_id", "unique_id").len()
    counts = counts.with_columns(
        (((pl.col("len").cast(pl.Int64) - context - horizon) // stride) + 1).clip(lower_bound=0).alias("capacity")
    ).filter(pl.col("capacity") > 0).sort("split", "study_group", "user_id", "unique_id")
    eligible = counts["unique_id"]
    # drop_if_all_null: without it, a segment with no glucose reading at all took the
    # 0.0 fallback and was written into the bundle as 250,000-window fodder whose entire
    # target span reads zero -- 3,491 such windows in v1, which MARD cannot divide by.
    stamped = impute_and_sort(stamped.filter(pl.col("unique_id").is_in(eligible.implode())),
                             ffill_bfill_columns=["glucose", "basal"],
                             zero_fill_columns=["bolus", "carbs"],
                             drop_if_all_null=("glucose",))
    return stamped, counts


def choose_origins(counts: pl.DataFrame, budgets: dict[str, int], seed: int) -> dict[str, np.ndarray]:
    """Balance studies by sqrt(size), then cap long records by equal patient allocation."""
    selected = {}
    for role, budget in budgets.items():
        c = counts.filter(pl.col("split") == role)
        studies = c.group_by("study_group").agg(pl.col("capacity").sum()).sort("study_group")
        caps = studies["capacity"].to_numpy()
        if int(caps.sum()) < budget:
            raise ValueError(f"{role}: requested {budget:,} windows but only {int(caps.sum()):,} are eligible")
        quotas = allocate(caps, budget, np.sqrt(caps))
        for study, quota in zip(studies["study_group"], quotas):
            sc = c.filter(pl.col("study_group") == study)
            people = sc.group_by("user_id").agg(pl.col("capacity").sum()).sort("user_id")
            pquotas = allocate(people["capacity"].to_numpy(), int(quota), np.ones(len(people)))
            for subject, pquota in zip(people["user_id"], pquotas):
                segments = sc.filter(pl.col("user_id") == subject).sort("unique_id")
                sizes = segments["capacity"].to_numpy()
                rng = np.random.default_rng(seed_for(seed, role, study, subject))
                draws = np.sort(rng.choice(int(sizes.sum()), int(pquota), replace=False))
                start = 0
                for uid, size in zip(segments["unique_id"], sizes):
                    selected[uid] = draws[(draws >= start) & (draws < start + size)] - start
                    start += int(size)
    return selected


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def drop_known_time_of_unfitted_people(counts: pl.DataFrame) -> pl.DataFrame:
    """Remove the `tune_known` eligibility of anyone with no `fit` eligibility.

    `tune_known` is the fitted people's later time, and it is reported apart from `tune_new`
    for that reason alone. A person who contributes no fitting windows is not a fitted person
    by any reading, so scoring them there reports a known-person metric computed on strangers:
    not an inaccuracy of the size of the group, but the partition measuring the opposite of
    what its name claims.

    Such people exist because every one of their fitting-side segments carries no glucose
    reading at all, so they are emptied from `fit` before capacity is counted while their
    later time survives. The audit's disjunction -- give them real origins, or keep them out
    of `tune_known` -- has one live arm, because "real origins" is not a branch the data
    supports. Eleven people were emptied from `fit` in `covariate_screen_250k_48h_v2` and eight
    of them kept `tune_known` origins, 0.6 per cent of that partition; the decision to drop
    them is the launching seat's and is recorded in `docs/metabonet/ZERO_TARGET_AUDIT.md`.

    **This deliberately does not share an implementation with
    :func:`refuse_known_people_absent_from_fit`, and neither should import the other.** This
    function decides from the eligibility table, per person, before any origin is chosen; that
    one reads the two finished Parquets and compares them. Two implementations of one rule is
    normally a smell and here it is the point: a writer that filtered on the same set-membership
    the guard checks would make the guard compare a convention against itself and agree
    perfectly, which this repository has a named rule against and which is worse than no guard,
    because the artifact moves from honestly unverified to apparently verified. Same conclusion
    from two vantage points is the only reason their agreement carries information.
    """
    fitted = (counts.filter(pl.col("split") == "fit")
              .select("study_group", "user_id").unique())
    before = counts.filter(pl.col("split") == "tune_known").height
    kept = counts.join(fitted.with_columns(pl.lit(True).alias("_fitted")),
                       on=["study_group", "user_id"], how="left")
    kept = kept.filter(~((pl.col("split") == "tune_known") & pl.col("_fitted").is_null()))
    dropped_people = (counts.filter(pl.col("split") == "tune_known")
                      .select("study_group", "user_id").unique()
                      .join(fitted, on=["study_group", "user_id"], how="anti"))
    if dropped_people.height:
        after = kept.filter(pl.col("split") == "tune_known").height
        print(f"tune_known: dropped {dropped_people.height} person(s) with no fit windows "
              f"({before - after} eligible sequence(s)); they are not fitted people and "
              "cannot be scored as known", flush=True)
    return kept.drop("_fitted")


def refuse_known_people_absent_from_fit(staging: Path) -> None:
    """Refuse a bundle whose `tune_known` holds a person `fit` does not.

    ``tune_known`` means *the fitted people's later time*. A person in it who never appears in
    ``fit`` is not known to the model, so a row validated on them is measuring generalisation to
    a stranger while being reported as the known split -- which is the whole basis on which the
    two are read apart.

    It happens because a segment with no glucose is dropped before capacity is counted, on the
    fitting side only: the person loses their `fit` origins and keeps their `tune_known` ones.
    Eight people arrived that way in `covariate_screen_250k_48h_v2` on 2026-09-20, in a build
    made specifically to remove that defect, and the bundle looked entirely successful -- fresh
    content hash, matching window budgets, five minutes, no error (launching seat, who measured
    the partitions rather than trusting the build).

    Checked at build time rather than in a test, and refusing rather than warning, for the
    reason the ``BOARD=0`` contradiction guard gives: a test proves the builder is right about a
    fixture, and this has to hold for whatever the builder has just written. The staging
    directory is left in place so the failed bundle can be measured and diffed; it is never
    renamed into the published path, so nothing can consume it.

    **Keep the two artifacts apart.** A bundle already published with this shape is inconsistent
    *as read* rather than *on disk*, because the repaired reader drops those segments at read
    time; this refusal is about a bundle that is inconsistent on disk. Same cause, two different
    remedies, and "the bundle is broken" is not one fact (launching seat's distinction, worth
    more than the check).

    The key is ``source_file`` with ``id``, never ``id`` alone: 180 bare identifiers recur
    across studies, so a person-level claim keyed on the identifier silently merges people.
    """
    def people(role: str) -> set[tuple[str, str]]:
        frame = pl.scan_parquet(staging / f"{role}.parquet").select(
            pl.col("source_file").fill_null("unknown").cast(pl.String),
            pl.col("id").cast(pl.String),
        ).unique().collect(engine="streaming")
        return set(zip(frame["source_file"].to_list(), frame["id"].to_list()))

    fit, known = people("fit"), people("tune_known")
    stranded = sorted(known - fit)
    if not stranded:
        return
    shown = ", ".join(f"{src}:{sid}" for src, sid in stranded[:10])
    raise RuntimeError(
        f"{len(stranded)} person(s) are in tune_known and not in fit: {shown}"
        + (" ..." if len(stranded) > 10 else "")
        + ". `tune_known` is the fitted people's later time, so a person the model never fitted "
          "makes that split measure generalisation to a stranger while being reported as known. "
          "This is the defect ZERO_TARGET_AUDIT.md describes: a glucose-free segment is dropped "
          "before capacity is counted on the fitting side only, so the person loses their fit "
          "origins and keeps their tune_known ones. Either give them real origins in fit or keep "
          "them out of tune_known entirely. The staging directory is left in place so it can be "
          f"measured: {staging}"
    )


def partition_patients(train: Path, manifest: dict, scratch: Path) -> list[tuple[int, str]]:
    """Stream only screen subjects and required columns to patient-sized files.

    The only corpus-wide join streams against a tiny manifest lookup. Sorting,
    window expressions and metadata joins operate on one patient's observations.
    Integer directory keys also keep source-supplied identifiers out of paths.
    """
    subjects = sorted(s["subject_id"] for s in manifest["subjects"]
                      if s["role"] in ("fit", "tune_new"))
    lf = pl.scan_parquet(train)
    names = lf.collect_schema().names()
    wanted = ("source_file", "id", "date", "CGM", "basal", "bolus", "carbs",
              "insulin", "heartrate", "steps", "is_test", *METADATA_COLUMNS)
    subject = pl.concat_str([pl.col("source_file").fill_null("unknown"),
                             pl.col("id").cast(pl.String)], separator=":")
    mapping = pl.LazyFrame({"_screen_key": subjects,
                           "_screen_subject": pl.Series(range(len(subjects)), dtype=pl.Int32)})
    # replace_strict with no default falls back to an in-memory map in Polars,
    # buffering the full projected corpus at its zip-broadcast node. A streaming
    # hash join builds only this tiny manifest lookup, after filtering raw rows.
    lf = (lf.filter(subject.is_in(subjects))
          .select([c for c in wanted if c in names])
          .with_columns(subject.alias("_screen_key"))
          .join(mapping, on="_screen_key", how="inner", maintain_order="left")
          .drop("_screen_key"))
    print(f"Streaming {len(subjects)} eligible patients into temporary Parquet partitions", flush=True)
    # A large per-file target holds almost every patient's complete record in
    # separate writer buffers simultaneously. Flush small fragments instead;
    # the canonical adapter reads the ordered glob for one patient at a time.
    lf.sink_parquet(pl.PartitionBy(scratch, key="_screen_subject", include_key=False,
                                   max_rows_per_file=8192, approximate_bytes_per_file=1_048_576),
                    compression="zstd", row_group_size=2048, mkdir=True, engine="streaming")
    return list(enumerate(subjects))


def build_screen(train: Path, manifest_path: Path, out: Path, *, context: int = 576,
                 horizon: int = 24, stride: int = 6, seed: int = 20260918,
                 train_windows: int = 250_000, val_windows: int = 25_000) -> Path:
    """Atomically publish three compressed Parquets and their reproducibility manifest."""
    if min(context, horizon, stride, train_windows, val_windows) <= 0:
        raise ValueError("context, horizon, stride and window budgets must be positive")
    manifest = load_manifest(manifest_path)
    config = dict(version=VERSION, context=context, horizon=horizon, stride=stride,
                  seed=seed, train_windows=train_windows, val_windows_per_role=val_windows,
                  manifest_hash=manifest["content_hash"])
    if train.exists():
        stat = train.stat()
        config.update(source_size=stat.st_size, source_mtime_ns=stat.st_mtime_ns)
    if out.exists():
        previous = json.loads((out / "screen.json").read_text())
        if any(previous["config"].get(k) != v for k, v in config.items()):
            raise ValueError(f"Existing cache {out} has a different configuration or input; choose a new directory")
        verify_screen(out, previous)
        print(f"Verified existing screen: {out}", flush=True)
        return out
    if not train.is_file():
        raise FileNotFoundError(f"No cached screen or source corpus: {train}. Fetch the saved bundle with git lfs pull.")
    staging = out.with_name(out.name + ".building")
    staging.mkdir(parents=True, exist_ok=False)  # also refuses a concurrent build
    scratch = staging / "canonical"
    scratch.mkdir()
    try:
        patients = partition_patients(train, manifest, scratch / "raw")
        all_counts = []
        for number, subject in patients:
            raw_dir = scratch / "raw" / f"_screen_subject={number}"
            if not raw_dir.exists():
                continue
            raw_path = raw_dir / "*.parquet"
            frame = to_canonical_frame(raw_path, keep_user_ids=[subject], holdout_fraction=None)
            if frame.is_empty():
                shutil.rmtree(raw_dir)
                continue
            frame, counts = prepare_frame(frame, manifest, context, horizon, stride)
            frame.write_parquet(scratch / f"{number}.parquet", compression="zstd")
            # Metadata must include earlier observations even when their segment
            # was too short for a window. The as-of join later cannot see ahead.
            metadata_timeline(pl.scan_parquet(raw_path)).write_parquet(
                scratch / f"{number}.metadata.parquet", compression="zstd")
            all_counts.append(counts)
            shutil.rmtree(raw_dir)
            del frame
            if (number + 1) % 25 == 0 or number + 1 == len(patients):
                print(f"Prepared {number + 1}/{len(patients)} patients", flush=True)
        if not all_counts:
            raise ValueError("No sources from the manifest occur in the input")
        counts = pl.concat(all_counts).sort("split", "study_group", "user_id", "unique_id")
        counts = drop_known_time_of_unfitted_people(counts)
        budgets = {"fit": train_windows, "tune_known": val_windows, "tune_new": val_windows}
        selected = choose_origins(counts, budgets, seed)
        writers: dict[str, pq.ParquetWriter] = {}
        totals = {r: 0 for r in ROLES}
        try:
            for number, subject in patients:
                path = scratch / f"{number}.parquet"
                if not path.exists():
                    continue
                # Push the sampled sequence filter into the patient scan, before
                # materializing values or joining metadata to forecast origins.
                uids = [uid for uid in counts.filter(pl.col("user_id") == subject)["unique_id"]
                        if len(selected.get(uid, ())) > 0]
                frame = pl.scan_parquet(path).filter(pl.col("unique_id").is_in(uids)).collect(engine="streaming")
                meta_path = scratch / f"{number}.metadata.parquet"
                timeline = pl.read_parquet(meta_path)
                for (uid,), group in frame.group_by("unique_id", maintain_order=True):
                    offsets = selected.get(uid, np.empty(0, dtype=np.int64)) * stride
                    if not len(offsets):
                        continue
                    group = group.sort("ds")
                    role = group["split"][0]
                    source = group["study_group"][0]
                    subject = group["user_id"][0]
                    sid = subject[len(source) + 1:]
                    raw = group.select(CHANNELS).to_numpy().astype(np.float32)
                    dates = group["ds"]
                    for first in range(0, len(offsets), 256):
                        starts = offsets[first:first + 256]
                        ends = starts + context
                        x = np.stack([raw[s:e] for s, e in zip(starts, ends)])
                        y = np.stack([raw[e:e + horizon, 0] for e in ends])
                        carbs = np.stack([raw[e:e + horizon, 3] for e in ends])
                        origins = pl.DataFrame({"source_file": [source] * len(starts),
                                                "id": [sid] * len(starts),
                                                "date": dates.gather(ends - 1)})
                        meta = metadata_at_origins(timeline, origins)
                        record = origins.with_columns(pl.lit(role).alias("partition"),
                                                      pl.lit(uid).alias("sequence_id")).hstack(meta)
                        table = record.to_arrow()
                        for name, values in (("history", x), ("target", y), ("future_carbs", carbs)):
                            width = int(np.prod(values.shape[1:]))
                            array = pa.FixedSizeListArray.from_arrays(pa.array(values.ravel()), width)
                            table = table.append_column(name, array)
                        if role not in writers:
                            writers[role] = pq.ParquetWriter(staging / f"{role}.parquet", table.schema,
                                                            compression="zstd")
                        writers[role].write_table(table, row_group_size=256)
                        totals[role] += len(starts)
                del frame, timeline
                path.unlink()
                meta_path.unlink()
                if (number + 1) % 25 == 0 or number + 1 == len(patients):
                    print(f"Saved {number + 1}/{len(patients)} patients: cumulative windows {totals}", flush=True)
        finally:
            for writer in writers.values():
                writer.close()
        if totals != budgets:
            raise RuntimeError(f"Written window counts {totals} disagree with requested {budgets}")
        refuse_known_people_absent_from_fit(staging)
        files = {f"{r}.parquet": file_sha(staging / f"{r}.parquet") for r in ROLES}
        info = {"config": config, "rows": totals, "files": files,
                "sampling": f"sqrt study capacity, equal patients within study, random stride-{stride} origins",
                "future_policy": "recorded future carbs, matching the parent's imputed event path; announcement provenance is not established"}
        info["content_hash"] = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()
        (staging / "screen.json").write_text(json.dumps(info, indent=2) + "\n")
        counts.write_parquet(staging / "eligible_counts.parquet")
        coverage = []
        for role in ROLES:
            sample = pl.scan_parquet(staging / f"{role}.parquet")
            coverage.append(sample.group_by("source_file").agg(
                pl.len().alias("windows"), pl.col("id").n_unique().alias("subjects"),
                *[pl.col(c).is_not_null().mean().alias(c) for c in METADATA_COLUMNS]
            ).with_columns(pl.lit(role).alias("partition")).collect(engine="streaming"))
        pl.concat(coverage).write_parquet(staging / "metadata_coverage.parquet")
        shutil.rmtree(scratch)
        staging.rename(out)
        print(f"Published {out}: {info['content_hash']}", flush=True)
        return out
    except Exception:
        # Failed output is never accepted as a cache. Keep it for diagnosis;
        # the operator may rename/remove this task's .building directory.
        raise


def verify_screen(path: Path, info: dict[str, Any]) -> None:
    digest_info = {k: v for k, v in info.items() if k != "content_hash"}
    digest = hashlib.sha256(json.dumps(digest_info, sort_keys=True).encode()).hexdigest()
    if digest != info["content_hash"]:
        raise ValueError("Screen manifest content hash mismatch")
    for name, expected in info["files"].items():
        with (path / name).open("rb") as f:
            if f.read(48).startswith(b"version https://git-lfs.github.com/spec/v1"):
                raise ValueError(f"{path / name} is an LFS pointer; run git lfs pull to fetch the Parquet data")
        if file_sha(path / name) != expected:
            raise ValueError(f"Screen parquet checksum mismatch: {name}")


class ParquetWindowDataset(Dataset):
    """No sampling or window construction at training time; all rows are frozen."""
    def __init__(self, table: pa.Table, config: dict, encoder: dict, future: bool) -> None:
        from citras.citras_spec import identity_scaler

        self.input_steps, self.horizon = config["context"], config["horizon"]
        self.channels = CHANNELS
        def matrix(name: str, shape: tuple[int, ...]) -> np.ndarray:
            values = table[name].combine_chunks().values.to_numpy(zero_copy_only=False)
            return values.reshape(len(table), *shape).copy()
        self.x = matrix("history", (self.input_steps, 4))
        self.y = matrix("target", (self.horizon,))
        self.carbs = matrix("future_carbs", (self.horizon,)) if future else None
        # Windows a bundle built before 2026-09-18 may carry with a fabricated target. The
        # builder above no longer makes them, but the v1 bundle on disk holds 3,491 of them in
        # its fitting partition and they are not re-cut for an arm that only reads it: a target
        # of zero is not a glucose reading, and the training loss divides by it after clamping
        # its denominator, so it trains the model towards a value no patient can have instead of
        # refusing. Drop them here and say how many, because a silent 1.4 percent is exactly the
        # defect that reached four scored rows before anybody noticed.
        usable = np.isfinite(self.y).all(axis=1) & (self.y > 0).all(axis=1)
        if not usable.all():
            print(
                f"  dropped {int((~usable).sum()):,} of {len(usable):,} cached windows whose "
                f"target span holds a non-positive or non-finite glucose value"
            )
            self.x, self.y = self.x[usable], self.y[usable]
            if self.carbs is not None:
                self.carbs = self.carbs[usable]
            table = table.filter(pa.array(usable))
        self.metadata = encode_metadata(pl.from_arrow(table.select(METADATA_COLUMNS)), encoder)
        self.study_groups = table["source_file"].to_pylist()
        self.partitions = table["partition"].to_pylist()
        self.series_ids = table["sequence_id"].to_pylist()
        self.origins = pl.from_arrow(table.select(["source_file", "id", "date", "partition", "sequence_id"]))
        for name in CHANNELS:
            setattr(self, f"scaler_{name}", identity_scaler())

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index: int):
        x = self.x[index]
        if self.metadata.shape[1]:
            m = np.broadcast_to(self.metadata[index], (self.input_steps, self.metadata.shape[1]))
            x = np.concatenate([x, m], axis=-1)
        pair = (torch.from_numpy(x), torch.from_numpy(self.y[index]))
        if self.carbs is None:
            return pair
        future = np.full((self.horizon, 4), np.nan, dtype=np.float32)
        future[:, 3] = self.carbs[index]
        return (*pair, torch.from_numpy(future))


def load_screen(path: Path, *, group: str, context: int, horizon: int,
                manifest_hash: str, future_channels: str) -> tuple[Any, Any, dict, dict]:
    info = json.loads((path / "screen.json").read_text())
    cfg = info["config"]
    if cfg["version"] != VERSION or (context, horizon, manifest_hash) != (
            cfg["context"], cfg["horizon"], cfg["manifest_hash"]):
        raise ValueError("Screen version/context/horizon/manifest does not match this training run")
    if future_channels not in ("", "none", "carbs"):
        raise ValueError("This screen exposes future carbs only; no future glucose or insulin")
    verify_screen(path, info)
    train = pq.read_table(path / "fit.parquet")
    val = pa.concat_tables([pq.read_table(path / f"{r}.parquet") for r in ROLES[1:]])
    for table, allowed in ((train, {"fit"}), (val, set(ROLES[1:]))):
        if not set(table["partition"].to_pylist()).issubset(allowed):
            raise ValueError("Cached rows crossed the training/validation partition boundary")
    if group not in GROUPS:
        raise ValueError(f"Unknown metadata group {group!r}; expected {tuple(GROUPS)}")
    # All arms share the exact same architecture and fit-only vocabulary.
    # Inactive groups are encoded as missing, so the matched continuation also
    # controls for the extra nonlinear branch and its parameter count.
    encoder = fit_encoder(pl.from_arrow(train.select(METADATA_COLUMNS)), "all")
    encoder.update({"group": group, "active_fields": list(GROUPS[group])})
    future = future_channels == "carbs"
    return (ParquetWindowDataset(train, cfg, encoder, future),
            ParquetWindowDataset(val, cfg, encoder, future), encoder, info)


def validate_parent(path: Path, manifest_hash: str, context: int, horizon: int,
                    future_channels: str, future_dropout: float) -> None:
    meta = json.loads((path / "tuning_meta.json").read_text())
    if not (path / "best_model.pt").is_file():
        raise FileNotFoundError(path / "best_model.pt")
    expected = {"model_type": "citras", "input_steps": context, "horizon": horizon,
                "manifest_hash": manifest_hash, "citras_adapt": "full"}
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"Screen parent {key}={meta.get(key)!r}; expected {value!r}")
    from citras.citras_spec import meta_future_channels

    names = tuple(c for c in future_channels.split(",") if c and c != "none")
    if meta_future_channels(meta) != names or float(meta.get("future_dropout", 0)) != future_dropout:
        raise ValueError("Keep the parent's future input declaration and dropout fixed in this metadata screen")
    if meta.get("refit") or meta.get("train_partitions", "fit") != "fit":
        raise ValueError("A refitted parent has already trained on tune_known and cannot initialize this screen")
    if meta.get("citras_metadata_schema", {}).get("fields"):
        raise ValueError("The first covariate screen must start from a parent without metadata")


def screen_optimizer(model: torch.nn.Module, cfg: dict):
    backbone, metadata = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (metadata if name.startswith("metadata_head.") else backbone).append(parameter)
    groups = [{"params": backbone, "lr": cfg["lr"]}]
    if metadata:
        groups.append({"params": metadata, "lr": cfg["metadata_lr"]})
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    return optimizer, scheduler


def score_screen(model: torch.nn.Module, dataset: ParquetWindowDataset, run_dir: Path,
                 device: torch.device, batch_size: int) -> None:
    """Save true 60-minute results for each tuning population, never a board row."""
    from common.metrics import calculate_mard, calculate_rmse, calculate_dts_error_grid
    from common.model_spec import infer_batch_xy

    if dataset.horizon < 12:
        raise ValueError("The screen's 60-minute metric needs at least 12 forecast steps")
    model.eval()
    target, prediction = [], []
    with torch.no_grad():
        for batch in torch.utils.data.DataLoader(dataset, batch_size=batch_size):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                y, p = infer_batch_xy(model, batch, device)
            target.append(y[:, 11].float().cpu().numpy())
            prediction.append(p[:, 11].float().cpu().numpy())
    y, p = np.concatenate(target), np.concatenate(prediction)
    rows = dataset.origins.with_columns(pl.Series("target_60", y), pl.Series("pred_60", p))
    rows.write_parquet(run_dir / "screen_predictions_60.parquet", compression="zstd")
    metrics = []
    for role in ROLES[1:]:
        for source in [None, *sorted(set(dataset.study_groups))]:
            use = rows.filter(pl.col("partition") == role)
            if source is not None:
                use = use.filter(pl.col("source_file") == source)
            if use.is_empty():
                continue
            true, pred = use["target_60"].to_numpy(), use["pred_60"].to_numpy()
            metrics.append({"partition": role, "source_file": source or "ALL", "n": len(use),
                            "mard_60": float(calculate_mard(pred, true)),
                            "rmse_60": float(calculate_rmse(pred, true)),
                            "dts_a_60": float(calculate_dts_error_grid(pred, true)["DTS_A_ZONE_PERCENT"])})
    (run_dir / "screen_metrics_60.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print("Screen 60-minute tuning metrics:", json.dumps([m for m in metrics if m["source_file"] == "ALL"]))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, default=Path("data/input/metabonet/train.parquet"))
    p.add_argument("--manifest", type=Path, default=Path("docs/metabonet/results/manifest_v1.json"))
    p.add_argument("--out", type=Path, default=Path("data/input/metabonet/covariate_screen_250k_48h_v1"))
    p.add_argument("--context", type=int, default=576)
    p.add_argument("--horizon", type=int, default=24)
    p.add_argument("--stride", type=int, default=6)
    p.add_argument("--seed", type=int, default=20260918)
    p.add_argument("--train-windows", type=int, default=250_000)
    p.add_argument("--val-windows", type=int, default=25_000)
    args = p.parse_args()
    build_screen(args.train, args.manifest, args.out, context=args.context, horizon=args.horizon,
                 stride=args.stride, seed=args.seed, train_windows=args.train_windows,
                 val_windows=args.val_windows)


if __name__ == "__main__":
    main()
