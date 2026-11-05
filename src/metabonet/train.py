"""Train SugarOne or SugarJepa2 on official MetaboNet ``train.parquet``.

Competition metrics (printed after each eval split) are 60-minute last-step
MARD, DTS-A, and RMSE — same formulas as the live board. Primaries are MARD
and DTS-A; RMSE is a tiebreaker.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from collections.abc import Mapping
from typing import Annotated

import numpy as np
import polars as pl
import torch
import typer

from common.data.loading import normalize_study_groups_column
from common.evaluation.device import resolve_torch_device
from common.losses import LOSS_MSE, TRAIN_LOSS_NAMES
from common.manifest import (
    load_manifest,
    resolve_manifest_path,
    ROLE_FIT,
    ROLE_TUNE_KNOWN,
    ROLE_TUNE_NEW,
    apply_manifest,
)
from common.checkpoint import resolve_encoder_checkpoint
from common.paths import (
    DEFAULT_JEPA_288_ENCODER,
    DEFAULT_METABONET_TRAIN,
    DEFAULT_RUNS_ROOT,
    reserve_run_dir,
    resolve_project_path,
)
from common.data.metabonet import (
    DEFAULT_HOLDOUT_FRACTION,
    is_metabonet_path,
    to_canonical_frame,
)
from metabonet.results import FUTURE_NONE, PAST_CHANNELS, train_data_provenance
from metabonet.results import portable_path as portable_run_path
from nf_baselines.nf_spec import DEFAULT_NF_ARCH
from gbm_baselines.train_gbm import DEFAULT_MAX_WINDOWS
from naive_baselines.naive_model import DEFAULT_SLOPE_STEPS, normalize_method
from naive_baselines.naive_spec import DEFAULT_NAIVE_METHOD
from sugar_one.train_sugar_one import (
    _model_kwargs,
    build_datasets,
    impute_and_sort,
    make_model as make_sugar_one_model,
    run_train_and_eval as run_sugar_one_train,
)

MODEL_SUGAR_ONE: str = "sugar_one"
MODEL_SUGAR_JEPA2: str = "sugar_jepa2"
#: The true JEPA forecaster: pretrained encoder and predictor, plus a decoder (src/cf_jepa/forecaster.py).
MODEL_JEPA_FORECASTER: str = "jepa_forecaster"
MODEL_NF: str = "nf"
MODEL_NAIVE: str = "naive"
MODEL_SF: str = "sf"
MODEL_GBM: str = "gbm"
MODEL_KANMIXER: str = "kanmixer"
MODEL_CONV_TRANSFORMER: str = "conv_transformer"
MODEL_CITRAS: str = "citras"
# NOT `from citras.adapt import ...`: importing any `citras` submodule runs
# citras/__init__.py, which reaches common.fm -> common.data.metabonet
# -> this module. The cycle only closes when the process enters through
# common.fm, so it survives the test suite and dies twelve seconds into a job.
# The CLI default is the bare string; `citras.adapt` still owns the vocabulary,
# and test_citras_spec pins this literal to it.
CITRAS_ADAPT_DEFAULT: str = "full"
MODEL_T0: str = "t0"
# Same rule as CITRAS_ADAPT_DEFAULT: `t0_fm.adapt` owns the vocabulary, this is the
# bare string the CLI carries, and test_t0_spec pins the two together. LoRA is the
# default because it is upstream's own recipe for this checkpoint.
T0_ADAPT_DEFAULT: str = "lora"
MODEL_CHRONOS: str = "chronos"
MODEL_ZEUS: str = "zeus"
#: Toto 2.0 (Datadog), fine-tuned forward only through the shared loop (C58).
MODEL_TOTO: str = "toto"
#: The forecasters brought up to the inpainting contract by C55 (scaling-slate slots 9 to 17),
#: Zeus (C57, slots 4 and 5) and Toto 2.0 (C58, slots 6 to 8).
CONTRACT_FAMILIES: tuple[str, ...] = ("conv_transformer", "chronos", "t0", "zeus", "toto")
# TabPFN: a prior-data fitted network in the seat the gradient-boosting family
# occupies. "Training" installs a context rather than moving a weight, so the
# default --tabpfn-adapt is `incontext` and needs no gradient step at all.
MODEL_TABPFN: str = "tabpfn"

#: The families that can actually read an announced-future block, and so the families
#: ``--future-channels`` may be given to. The competition permits conditioning on inputs a
#: user genuinely knows before the fact -- a planned meal, a planned bolus -- and asks that
#: the submission declare it, and the declaration is written into the run's metadata and
#: onto the leaderboard row. A family that has no such path would build its windows
#: past-only and record the declaration anyway, which is a false claim on the board rather
#: than a crash, so the flag is refused rather than ignored.
#: ``nf`` joined the set with code item W24.B. Not every NeuralForecast architecture can
#: read a future -- the wrapper refuses one whose ``EXOGENOUS_FUTR`` is False rather than
#: dropping the channels -- so the membership here says the family has the route and the
#: architecture check happens where the model is built.
#: Announced future covariates are out of scope for this research tree.
FUTURE_CAPABLE_MODELS: frozenset[str] = frozenset()

#: Families whose weights go through the shared loop's ``run_train_and_eval`` and can
#: therefore start from one of our own ``best_model.pt`` files (``--init-from``).
#: SugarJepa2 has its own loop, and naive / sf / gbm have no weights to load.
INIT_FROM_FAMILIES: frozenset[str] = frozenset(
    {"sugar_one", "nf", "conv_transformer", "citras"}
)
#: The families whose trainer can carry on from a ``last_checkpoint.pt`` -- the file
#: ``run_sugar_one_train`` and its SugarJepa2 counterpart write at the end of every epoch,
#: holding the weights, the optimizer, the scheduler, the epoch counter and the
#: early-stopping state. A resume is what lets a long arm be *paused* to free its card for a
#: short one and taken up again as the same run rather than restarted as a new one, which is
#: the difference between costing an epoch and costing everything spent so far.
#:
#: This is deliberately not ``INIT_FROM_FAMILIES``. A warm start and a resume are different
#: operations: ``--init-from`` loads weights alone and begins a new run at epoch 1, while
#: this restores the whole optimisation and continues at the epoch after the last completed
#: one. ``nf`` is excluded although its trainer would accept the key, because ``--nf-arch``
#: takes a list and produces one run directory per architecture, so a single checkpoint
#: cannot say which of them it resumes. ``gbm`` and ``tabpfn`` never enter that loop at all,
#: and ``naive`` and ``sf`` keep no optimisation state worth restoring.
RESUME_FAMILIES: frozenset[str] = frozenset(
    {"sugar_one", "conv_transformer", "citras"}
)
# Same rule again: `chronos_fm.adapt` owns the vocabulary, this is the bare string
# the CLI carries, and test_chronos_spec pins the two together. Full is the
# default because LoRA matched but never beat it on CITRAS (W2.3, W2.6, W5.8)
# and costs more wall clock; the LoRA arm exists to check that on this backbone.
CHRONOS_ADAPT_DEFAULT: str = "full"


def default_citras_revision() -> str:
    """The pinned CITRAS-FM weights revision, from the one place that owns it.

    Resolved through a call rather than a module-level import because
    ``citras.predictor`` reaches ``common.fm`` -> ``common.data.metabonet`` ->
    ``metabonet``, and this module is what ``metabonet`` imports. Reading the
    sha off ``common.fm.weights`` at call time keeps one source of truth for the
    pin without closing that cycle.
    """
    from citras.predictor import DEFAULT_CITRAS_REVISION

    return DEFAULT_CITRAS_REVISION


def default_t0_revision(base_model: str) -> str:
    """The pinned revision of ``base_model`` (t0-alpha or t0-beta); same cycle, same call-time read."""
    from t0_fm.predictor import pinned_t0_revision

    return pinned_t0_revision(base_model)


def default_chronos_revision(model_id: str) -> str:
    """The pinned Chronos-2 weights revision for ``model_id``, read at call time.

    Two checkpoints share the family (28M ``autogluon/chronos-2-small`` and 120M
    ``amazon/chronos-2``), so the pin is looked up by repository id in the
    weights manifest rather than carried as one constant.
    """
    from common.fm.weights import FM_WEIGHTS

    for spec in FM_WEIGHTS:
        if spec.repo_id == model_id and spec.revision:
            return spec.revision
    raise ValueError(
        f"{model_id!r} has no pinned revision in common.fm.weights; pass "
        "--chronos-revision <sha> explicitly (an unpinned reload is a different model)"
    )


TRAIN_MODEL_NAMES: tuple[str, ...] = (
    MODEL_NF,
    MODEL_CITRAS,
    MODEL_CONV_TRANSFORMER,
    MODEL_GBM,
    MODEL_NAIVE,
    MODEL_SUGAR_ONE,
)
SMOKE_FRACTION: float = 0.01
SMOKE_EPOCHS: int = 1
SMOKE_STRIDE: int = 6
DEFAULT_VAL_FRACTION: float = 0.15


def sample_metabonet_user_ids(
    path: Path,
    *,
    fraction: float,
    seed: int,
) -> list[str]:
    """Sample a fraction of ``source_file:id`` subjects (series stay intact)."""
    if fraction <= 0 or fraction > 1:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    users = (
        pl.scan_parquet(path)
        .select(
            (
                pl.col("source_file").fill_null("unknown")
                + pl.lit(":")
                + pl.col("id").cast(pl.Utf8)
            ).alias("user_id")
        )
        .unique()
        .collect(engine="streaming")
    )
    # `.unique()` (streaming) does not guarantee row order, so the same seed
    # would otherwise pick the same *indices* out of a differently-ordered list
    # and train on a different subject subset each run. Sort before sampling or
    # `--seed` reproduces nothing.
    ids = sorted(users["user_id"].to_list())
    if not ids:
        raise ValueError(f"No subjects in {path}")
    if fraction >= 1.0:
        return ids
    rng = np.random.default_rng(seed)
    n_keep = max(1, int(round(len(ids) * fraction)))
    chosen = rng.choice(np.array(ids, dtype=object), size=n_keep, replace=False)
    return [str(x) for x in chosen.tolist()]


def carve_val_from_train(
    frame: pl.DataFrame,
    *,
    val_fraction: float,
) -> pl.DataFrame:
    """Mark the last ``val_fraction`` of each train series as ``val``."""
    if val_fraction <= 0:
        return frame
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")
    train = frame.filter(pl.col("split") == "train")
    rest = frame.filter(pl.col("split") != "train")
    if train.is_empty():
        return frame
    cuts = train.group_by("unique_id").agg(
        pl.col("ds").quantile(1.0 - val_fraction).alias("_val_cut")
    )
    train = (
        train.join(cuts, on="unique_id", how="left")
        .with_columns(
            pl.when(pl.col("ds") >= pl.col("_val_cut"))
            .then(pl.lit("val"))
            .otherwise(pl.col("split"))
            .alias("split")
        )
        .drop("_val_cut")
    )
    return pl.concat([train, rest], how="vertical")


def split_canonical(
    frame: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    cols = [
        "unique_id",
        "ds",
        "glucose",
        "basal",
        "bolus",
        "carbs",
        "study_group",
        "split",
    ]
    table = frame.select(cols)
    train = table.filter(pl.col("split") == "train")
    val = table.filter(pl.col("split") == "val")
    test = table.filter(pl.col("split") == "test")
    return train, val, test


#: The manifest roles a refit trains on, and the one it validates on. ``tune_known`` is
#: the fitted people's later 15 % of time; folding it in gives every fitted person more
#: history. ``tune_new`` (201 people the screen never fitted) stays out as the
#: validation set -- METHODOLOGY §7 already names it the development number that
#: predicts the annual holdout -- so a refit still has metrics every epoch, early
#: stopping and checkpoint selection. Folding ``tune_new`` in too would leave only the
#: confirmation partitions to validate on, and those are spent once, after the freeze.
REFIT_TRAIN_ROLES: tuple[str, ...] = (ROLE_FIT, ROLE_TUNE_KNOWN)
REFIT_VAL_ROLES: tuple[str, ...] = (ROLE_TUNE_NEW,)
SCREEN_TRAIN_ROLES: tuple[str, ...] = (ROLE_FIT,)
SCREEN_VAL_ROLES: tuple[str, ...] = (ROLE_TUNE_KNOWN, ROLE_TUNE_NEW)


def partition_frames(
    stamped: pl.DataFrame, *, refit: bool = False
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """``(train, val)`` from a manifest-stamped frame, by its ``split`` column.

    The screen trains on ``fit`` and validates on ``tune_known`` ∪ ``tune_new``.
    A refit -- METHODOLOGY §4's final step for a finalist -- trains on ``fit`` ∪
    ``tune_known`` and validates on ``tune_new``. Never a training run without a
    held-out set: Anton's rule of 2026-09-15, after a first version of this
    function folded every tuning row in and left nothing to compute a metric on.
    Confirmation stays out in both cases.
    """
    train_roles, val_roles = (
        (REFIT_TRAIN_ROLES, REFIT_VAL_ROLES) if refit else (SCREEN_TRAIN_ROLES, SCREEN_VAL_ROLES)
    )
    train_df = stamped.filter(pl.col("split").is_in(list(train_roles)))
    val_df = stamped.filter(pl.col("split").is_in(list(val_roles)))
    return train_df, val_df


def _manifest_splits(
    train_path: Path,
    manifest: Mapping[str, object],
    *,
    sources: list[str] | None,
    echo: bool,
    refit: bool = False,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Resolve splits from ``manifest_v1`` instead of ad-hoc fractions.

    ``holdout_fraction=None``: the manifest already decides every partition,
    and letting the adapter carve its own holdout first would silently move
    the boundary the manifest pinned.

    The confirmation partitions are withheld, so ``test`` comes back empty.
    Confirmation is spent once after a candidate freeze; handing it to every
    training run is how a holdout quietly turns into a validation set. The
    live board score is a separate matter -- it comes from ``metabonet submit``
    against ``test.parquet``, which no manifest partition touches.

    ``refit`` folds ``tune_known`` into training and keeps ``tune_new`` as ``val``
    (see :func:`partition_frames`).
    """
    subject_ids = sorted(e["subject_id"] for e in manifest["subjects"])
    frame = to_canonical_frame(
        train_path,
        sources=sources,
        keep_user_ids=subject_ids,
        holdout_fraction=None,
        unique_id_choice="sequence_id",
    )
    if frame.is_empty():
        raise ValueError(f"No rows after convert: {train_path}")
    stamped = apply_manifest(frame, manifest, subject_column="user_id")
    cols = [
        "unique_id",
        "ds",
        "glucose",
        "basal",
        "bolus",
        "carbs",
        "study_group",
        "split",
    ]
    stamped = stamped.select(cols)
    train_df, val_df = partition_frames(stamped, refit=refit)
    test_df = stamped.clear()
    train_df = normalize_study_groups_column(impute_and_sort(train_df))
    val_df = normalize_study_groups_column(impute_and_sort(val_df))
    if echo:
        typer.echo(
            f"manifest_v1 hash={manifest['content_hash']} | "
            f"{manifest['totals']['subjects']:,} subjects "
            f"(fit={manifest['totals']['fit']:,}, "
            f"tune_new={manifest['totals']['tune_new']:,})"
        )
        if refit:
            typer.echo(
                f"REFIT: train={len(train_df):,} rows = fit + tune_known | "
                f"val={len(val_df):,} rows = tune_new only (new-person validation, every epoch) | "
                "test=0 (confirmation withheld until freeze)"
            )
        else:
            typer.echo(
                f"Splits: train={len(train_df):,} | val={len(val_df):,} | "
                "test=0 (confirmation withheld until freeze)"
            )
    return train_df, val_df, test_df


def load_canonical_splits(
    train_path: Path,
    *,
    fraction: float,
    seed: int,
    holdout: float,
    val_fraction: float,
    sources: list[str] | None = None,
    keep_user_ids: list[str] | None = None,
    echo: bool = True,
    manifest: Mapping[str, object] | None = None,
    refit: bool = False,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """MetaboNet ``train.parquet`` → imputed, sorted (train, val, test) frames.

    The one data path every trainer in the repo shares: subject sampling by
    seed, per-subject chronological holdout, val carved from the end of each
    train span, canonical columns, forward-fill imputation.
    """
    train_path = resolve_project_path(train_path)
    if not train_path.is_file():
        raise FileNotFoundError(f"MetaboNet train parquet not found: {train_path}")
    if not is_metabonet_path(train_path):
        raise ValueError(f"{train_path} is not a MetaboNet parquet (need CGM, id, date)")

    if manifest is not None:
        return _manifest_splits(
            train_path, manifest, sources=sources, echo=echo, refit=refit
        )
    if refit:
        # The roles a refit folds together are the manifest's. Without one there is
        # no tune partition to fold, only a val fraction carved by seed, and a
        # "refit" on that would be an ordinary run with its validation deleted.
        raise ValueError("refit requires a manifest: the tuning partitions it folds in are manifest roles")

    keep_ids = list(keep_user_ids) if keep_user_ids else None
    if fraction < 1.0:
        sampled = sample_metabonet_user_ids(train_path, fraction=fraction, seed=seed)
        keep_ids = sorted(set(sampled) & set(keep_ids)) if keep_ids else sampled
        if echo:
            typer.echo(
                f"Sampled {len(keep_ids):,} / subjects at fraction={fraction} (seed={seed})"
            )

    frame = to_canonical_frame(
        train_path,
        sources=sources,
        keep_user_ids=keep_ids,
        holdout_fraction=holdout if holdout > 0 else None,
        unique_id_choice="sequence_id",
    )
    if frame.is_empty():
        raise ValueError(f"No rows after convert: {train_path}")
    frame = carve_val_from_train(frame, val_fraction=val_fraction)
    train_df, val_df, test_df = split_canonical(frame)
    train_df = normalize_study_groups_column(impute_and_sort(train_df))
    val_df = normalize_study_groups_column(impute_and_sort(val_df))
    test_df = normalize_study_groups_column(impute_and_sort(test_df))
    if echo:
        typer.echo(
            f"Splits: train={len(train_df):,} | val={len(val_df):,} | test={len(test_df):,}"
        )
    return train_df, val_df, test_df


def _split_nf_archs(nf_arch: str) -> list[str]:
    """Split ``--nf-arch`` into the architectures to fit, in the order given.

    One name is the ordinary case and yields a one-element list, so every caller
    treats a single arm and a packed list the same way. A comma-separated list
    fits each architecture in turn over one prepared dataset; duplicates are
    dropped because two runs of the same architecture in one process would write
    two run directories that only a timestamp tells apart, and an empty value
    falls back to the default rather than training nothing at all.
    """
    seen: dict[str, None] = {}
    for piece in str(nf_arch).split(","):
        name = piece.strip()
        if name:
            seen.setdefault(name, None)
    return list(seen) or [DEFAULT_NF_ARCH]


def run_competition_train(
    *,
    model_name: str,
    train_path: Path,
    out_dir: Path,
    device_name: str,
    fraction: float,
    epochs: int,
    window_stride: int,
    seed: int,
    loss: str,
    holdout: float,
    val_fraction: float,
    batch_size: int,
    input_steps: int,
    horizon: int,
    val_window_stride: int | None = None,
    grad_accum_steps: int = 1,
    d_model: int,
    n_heads: int,
    n_blocks: int,
    ff_units: int,
    dropout: float,
    lr: float,
    weight_decay: float,
    patience: int,
    precision: str,
    num_workers: int,
    jepa_window: int,
    jepa_patch_size: int,
    jepa_embed_dim: int,
    jepa_layers: int,
    jepa_heads: int,
    jepa_norm: str,
    jepa_lr: float,
    jepa_init: str,
    freeze_jepa: bool,
    nf_arch: str,
    nf_kwargs: dict[str, object],
    naive_method: str,
    naive_slope_steps: int,
    sf_method: str,
    sf_n_jobs: int,
    sf_kwargs: dict[str, object],
    gbm_params: dict[str, object],
    gbm_max_windows: int,
    # --- tabpfn only -------------------------------------------------------
    tabpfn_adapt: str = "incontext",
    tabpfn_steps: str = "board",
    tabpfn_context_rows: int = 4_000,
    tabpfn_context_mode: str = "pool",
    tabpfn_context_stride: int = 1,
    tabpfn_max_windows: int = 200_000,
    tabpfn_model_version: str = "v3.5",
    tabpfn_target_space: str = "delta",
    tabpfn_n_estimators: int = 4,
    tabpfn_query_chunk: int = 8192,
    tabpfn_eval_windows: int = 20_000,
    tabpfn_finetune_step: int = 0,
    tabpfn_finetune_epochs: int = 30,
    tabpfn_finetune_chunk: int = 5_000,
    tabpfn_finetune_lr: float = 1e-5,
    tabpfn_epoch_timeout_seconds: float = 0,
    tabpfn_feature_set: str = "legacy",
    # --- jepa_forecaster only: the predictor is loaded too, and a decoder is added ---
    jepa_predictor_init: str = "",
    jepa_pred_lr: float = 0.0,
    jepa_pred_dim: int = 0,
    jepa_pred_layers: int = 2,
    jepa_pred_heads: int = 4,
    jepa_pred_extra_layers: int = 0,
    jepa_decoder: str = "mlp",
    jepa_decoder_hidden: int = 256,
    jepa_decoder_layers: int = 2,
    jepa_anchor: bool = True,
    citras_base_model: str = "hitachi-nlp/citras-fm",
    citras_revision: str = "",
    citras_covariates: bool = False,
    citras_adapt: str = CITRAS_ADAPT_DEFAULT,
    citras_lora_rank: int = 8,
    future_channels: str = "",
    future_dropout: float = 0.0,
    t0_base_model: str = "theforecastingcompany/t0-alpha",
    t0_revision: str = "",
    t0_covariates: bool = False,
    t0_adapt: str = T0_ADAPT_DEFAULT,
    t0_lora_rank: int = 8,
    t0_covariate_mode: str = "joint",
    external_pool: Path | None = None,
    ilet_pool: Path | None = None,
    full_ilet_pair: Path | None = None,
    gap_mode: bool = False,
    post_gap_steps: int = 48,
    gap_covariates: tuple[str, ...] = (),
    ragged_crop: str = "window",
    history_patch: int = 1,
    chronos_base_model: str = "autogluon/chronos-2-small",
    chronos_revision: str = "",
    chronos_covariates: bool = False,
    chronos_adapt: str = CHRONOS_ADAPT_DEFAULT,
    chronos_lora_rank: int = 8,
    toto_size: str = "22m",
    toto_revision: str = "",
    toto_covariates: bool = False,
    monitor: str = "val_loss",
    loss_endpoint_min: int = 0,
    kanmixer_kwargs: dict[str, object] | None = None,
    kanmixer_reg_weight: float = 1e-5,
    conv_stem: str = "multiscale",
    conv_encoder: str = "transformer",
    conv_kernels: str = "",
    min_input_steps: int = 0,
    compile_mode: str = "none",
    manifest_path: str = "",
    sources: list[str] | None = None,
    echo: bool = True,
    init_from: str = "",
    resume_from: str = "",
    refit: bool = False,
    screen_dir: str = "",
    citras_metadata: str = "none",
) -> Path:
    """Load MetaboNet train parquet, fit one global model, write a run dir.

    ``init_from`` names one of our own run directories whose ``best_model.pt``
    becomes the starting weights (the shared loop loads it, strictly, before
    training); ``refit`` folds ``tune_known`` into training and validates on
    ``tune_new`` alone. Together they are the finalist refit of METHODOLOGY §4.

    ``resume_from`` names a ``last_checkpoint.pt`` instead, and is the other
    thing entirely: the run carries on from the epoch after the one that file
    records, with its optimizer, its learning-rate schedule and its
    early-stopping counter as they were. It exists so that a long arm can be
    paused to free its device for a short one without losing what it has
    already done; the recipe it is resumed under must be the recipe it was
    launched under, because the checkpoint holds optimizer state shaped by
    those settings.
    """
    if model_name not in TRAIN_MODEL_NAMES:
        raise ValueError(
            f"Unknown model {model_name!r}. Choose one of: {', '.join(TRAIN_MODEL_NAMES)}"
        )
    train_path = resolve_project_path(train_path)
    if init_from and model_name not in INIT_FROM_FAMILIES:
        raise ValueError(
            f"--init-from is supported for {', '.join(sorted(INIT_FROM_FAMILIES))}; "
            f"{model_name} builds its weights elsewhere and would silently ignore them"
        )
    if resume_from and model_name not in RESUME_FAMILIES:
        raise ValueError(
            f"--resume-from is supported for {', '.join(sorted(RESUME_FAMILIES))}; "
            f"{model_name} keeps no resumable optimisation state and would silently "
            "start again from the beginning"
        )
    if resume_from and init_from:
        raise ValueError(
            "--resume-from and --init-from are different operations and cannot be "
            "combined: one continues a run, the other begins a new one from another "
            "run's weights. The warm start is already inside the checkpoint."
        )
    manifest = None
    if manifest_path:
        manifest = load_manifest(resolve_manifest_path(manifest_path))
    if citras_metadata != "none" and not screen_dir:
        raise ValueError("--citras-metadata currently requires the saved --screen-dir dataset")
    screen_info, metadata_schema = None, None
    if screen_dir:
        if model_name != MODEL_CITRAS or not manifest or refit or fraction != 1 or sources:
            raise ValueError("--screen-dir requires CITRAS, --manifest, --fraction 1, no source filter and no refit")
        if citras_adapt != "full" or not init_from or not citras_covariates:
            raise ValueError("The covariate screen requires full adaptation, --citras-covariates and an explicit --init-from parent")
        from metabonet.covariate_screen import load_screen, validate_parent

        validate_parent(Path(init_from), manifest["content_hash"], input_steps, horizon,
                        future_channels, future_dropout)
        train_ds, val_ds, metadata_schema, screen_info = load_screen(
            resolve_project_path(Path(screen_dir)), group=citras_metadata,
            context=input_steps, horizon=horizon, manifest_hash=manifest["content_hash"],
            future_channels=future_channels,
        )
        if window_stride != screen_info["config"]["stride"]:
            raise ValueError("--stride must match the saved screen's origin stride")
        if val_window_stride not in (None, screen_info["config"]["stride"]):
            raise ValueError("--val-stride must match the saved screen's origin stride")
        test_ds = None
    else:
        train_df, val_df, test_df = load_canonical_splits(
            train_path, manifest=manifest, fraction=fraction, seed=seed,
            holdout=holdout, val_fraction=val_fraction, sources=sources,
            echo=echo, refit=refit,
        )

    resolved_device = resolve_torch_device(device_name)
    device = torch.device(resolved_device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    if echo:
        typer.echo(f"Device: {device}")

    lookback = input_steps
    if model_name == MODEL_SUGAR_JEPA2:
        lookback = jepa2_lookback(
            input_steps, {"jepa_window": jepa_window}
        )
    # A family whose preprocessing differs from SugarOne's builds its own windows,
    # so that the scalers persisted for the run are the ones training applied.
    # CITRAS-FM is the case that matters: it normalises its own context and must
    # see raw mg/dL, which is what its spec's builder does and what the generic
    # `fit_scalers=True` path did not.
    dataset_spec = None
    announced = tuple(c for c in future_channels.split(",") if c and c != "none")
    if announced and model_name not in FUTURE_CAPABLE_MODELS:
        raise ValueError(
            f"--future-channels {future_channels!r} was given to --model {model_name}, which "
            f"has no announced-future path: its windows would be built past-only and the run "
            f"would still record the declaration, so the leaderboard row would claim a "
            f"conditioning the model never had. Families that can read it: "
            f"{', '.join(sorted(FUTURE_CAPABLE_MODELS))}"
        )
    if model_name == MODEL_CITRAS:
        from citras.citras_spec import CITRAS_SPEC

        dataset_spec = CITRAS_SPEC
    elif model_name == MODEL_T0:
        # Same reason: t0's CausalScaler standardises its own context.
        from t0_fm.t0_spec import T0_SPEC

        dataset_spec = T0_SPEC
    elif model_name == MODEL_CHRONOS:
        # Same reason: Chronos-2 instance-normalises its own context.
        from chronos_fm.chronos_spec import CHRONOS_SPEC

        dataset_spec = CHRONOS_SPEC
    elif model_name == MODEL_ZEUS:
        # Same reason: Zeus normalises each window's history itself, as its release does.
        from zeus_fm.spec import ZEUS_SPEC

        dataset_spec = ZEUS_SPEC
    elif model_name == MODEL_TOTO:
        # Same reason: Toto 2.0's causal scaler standardises its own context.
        from toto_fm.toto_spec import TOTO_SPEC

        dataset_spec = TOTO_SPEC
    elif model_name == MODEL_CONV_TRANSFORMER:
        # Not because its preprocessing differs -- its builder is the SugarOne one -- but
        # because it is the builder that knows which channels this arm announced, and the
        # generic path above has no way to be told.
        from conv_transformer.spec import CONV_TRANSFORMER_SPEC

        dataset_spec = CONV_TRANSFORMER_SPEC
    elif model_name == MODEL_NF and announced:
        # Same reason, and only when the arm announced something: the NeuralForecast
        # builder is the SugarOne one plus the announced block, so a past-only arm is
        # left on the generic path it was recorded with rather than routed through a
        # spec for the sake of uniformity.
        from nf_baselines.nf_spec import NF_SPEC as NF_DATASET_SPEC

        dataset_spec = NF_DATASET_SPEC
    if gap_mode and model_name not in (MODEL_CONV_TRANSFORMER, MODEL_CHRONOS, MODEL_ZEUS):
        raise typer.BadParameter("--gap-mode is built for conv_transformer, chronos and zeus")
    if gap_mode and post_gap_steps < 1:
        raise typer.BadParameter("--post-gap-steps must be positive in gap mode")
    from metabonet.forecast_contract import GAP_COVARIATES

    gap_covariates = tuple(gap_covariates)
    if gap_covariates:
        if not gap_mode:
            raise typer.BadParameter("--gap-covariates is read in gap mode only; add --gap-mode")
        if model_name not in (MODEL_CONV_TRANSFORMER, MODEL_CHRONOS):
            raise typer.BadParameter("--gap-covariates is built for conv_transformer and chronos; "
                                     "zeus reads glucose alone")
        unknown = sorted(set(gap_covariates) - set(GAP_COVARIATES))
        if unknown:
            raise typer.BadParameter(f"--gap-covariates {unknown} are not among {list(GAP_COVARIATES)}")
        if model_name == MODEL_CHRONOS and not chronos_covariates:
            raise typer.BadParameter("--gap-covariates for chronos needs --chronos-covariates")
    if history_patch != 1 and model_name != MODEL_CONV_TRANSFORMER:
        raise typer.BadParameter("--history-patch is a ConvTransformer option")
    if ragged_crop not in ("window", "batch"):
        raise typer.BadParameter("--ragged-crop is window or batch")
    if ragged_crop == "batch" and (model_name != MODEL_CONV_TRANSFORMER or not min_input_steps):
        raise typer.BadParameter("--ragged-crop batch is the ConvTransformer's ragged training; it needs "
                                 "--min-input-steps")
    # In gap mode a window reaches past the hidden span to the glucose after it, so the windows
    # are cut over gap + post future steps; the head still forecasts `horizon`.
    from metabonet.forecast_contract import GAP_STEPS

    window_future = GAP_STEPS + post_gap_steps if gap_mode else horizon
    if not screen_dir:
        train_ds, val_ds, test_ds = build_datasets(
            train_df, val_df, test_df, lookback, window_future,
            window_stride=window_stride, val_window_stride=val_window_stride,
            family_spec=dataset_spec,
            meta={"future_channels": future_channels, "future_dropout": future_dropout},
        )
    if len(train_ds) == 0:
        raise ValueError(
            f"No training windows (need {lookback + horizon} rows per series, "
            f"stride {window_stride})"
        )

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if model_name == MODEL_NF:
        label = f"{model_name}_{nf_arch.lower()}"
    elif model_name == MODEL_NAIVE:
        label = f"{model_name}_{naive_method}"
    elif model_name == MODEL_SF:
        label = f"{model_name}_{sf_method}"
    else:
        label = model_name
    run_name = f"metabonet_{label}_h{horizon}_{ts}"
    # Every family produces exactly one run directory; only the NeuralForecast
    # branch below can produce several, one per architecture in a packed list.
    # The name resolves to one second, so two runs of the same family at the same
    # horizon that got here together used to share a directory and overwrite each
    # other's checkpoint in silence. `reserve_run_dir` claims it atomically and
    # suffixes on collision; NeuralForecast reserves inside its own branch instead,
    # because a packed list names one directory per architecture and a reservation
    # here would leave an empty one behind.
    if model_name != MODEL_NF:
        run_name = reserve_run_dir(out_dir, run_name)
    run_dirs: list[Path] = []
    cfg: dict[str, object] = {
        "csv": str(train_path),
        "unique_id": "sequence_id",
        "model_type": model_name,
        # Declared for EVERY family, not only the three that can announce a future, and
        # `none` is an answer rather than an absence. The families that take future channels
        # overwrite this below with what the run was actually given.
        #
        # It is here because a MISSING key and a recorded `none` were being read as the same
        # thing downstream, and they are not. `metabonet.analysis.scaling` refuses to rank a
        # run whose covariates make it unsubmittable, and that check can only fire where the
        # run said what its covariates were: 3 of the 73 runs in the headroom ranking record
        # the key, so it is silent on the other 70 and those are ranked unchecked.
        #
        # Unchecked is not suspected, and holding them out would empty the table, so they stay
        # ranked and `SCALING.md` says in the table itself that the guarantee covers only the
        # rows that recorded their covariates. What this line removes is the residual: from
        # here a missing key can only mean "trained before the field existed", never "nobody
        # looked". Announced-future or known-covariate paths exist in seven places -- citras,
        # conv_transformer, nf_baselines, t0_fm, chronos_fm, cf_jepa and
        # common/data/sugar_one_dataset.py -- and when each acquired one was established for
        # two of them, so for a keyless run in the other five absence is genuinely unknown
        # rather than provably past-only. This is what makes the default correct instead of
        # merely defensible, and it does not depend on anybody re-deriving a per-family date
        # comparison. Raised, then corrected against its own evidence, by the launching seat
        # on 2026-09-19; taken before W24.B lands the first NeuralForecast run with an
        # announced future, which is the run the gap would first have swallowed.
        "future_cov": FUTURE_NONE,
        "mode": "global",
        "horizon": horizon,
        "input_steps": input_steps,
        "window_stride": window_stride,
        # The stride the validation and test windows were cut at. Equal to
        # window_stride unless --val-stride said otherwise; recorded so a row's
        # validation numbers can be read against the grid they were computed on.
        "val_window_stride": window_stride if val_window_stride is None else val_window_stride,
        "d_model": d_model,
        "n_heads": n_heads,
        "n_blocks": n_blocks,
        "ff_units": ff_units,
        "dropout": dropout,
        "epochs": epochs,
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum_steps,
        "precision": precision,
        "compile_mode": compile_mode,
        "disable_tf32": False,
        "num_workers": num_workers,
        "prefetch_factor": 4,
        "lr": lr,
        "weight_decay": weight_decay,
        "patience": patience,
        "log_every": 1,
        "ckpt_every_n_epochs": 0,
        "val_every_n_epochs": 1,
        "monitor": monitor,
        "loss_endpoint_min": loss_endpoint_min,
        # Empty unless this job is taking up a paused run. `run_sugar_one_train` and the
        # SugarJepa2 loop both read it, restore model/optimizer/scheduler/epoch/wait from
        # the file, and start at the epoch after the last completed one.
        "resume_from": portable_run_path(resume_from) if resume_from else "",
        # Provenance the leaderboard reads (metabonet.results.read_run_config):
        # where the weights started and which past channels the model consumes.
        # SugarOne-shaped windows carry all three channels; the families whose
        # model can ignore them overwrite ``covariates`` in their branch below.
        "init": f"run:{portable_run_path(init_from)}" if init_from else "scratch",
        "init_from": portable_run_path(init_from) if init_from else "",
        "covariates": PAST_CHANNELS,
        # A refit trains on fit ∪ tune_known and validates on tune_new alone.
        "refit": refit,
        "train_partitions": ",".join(REFIT_TRAIN_ROLES if refit else SCREEN_TRAIN_ROLES),
        "val_partitions": ",".join(REFIT_VAL_ROLES if refit else SCREEN_VAL_ROLES),
        # Progress from inside an epoch, which is otherwise a silence as long as the epoch.
        # The two counts below are kept as a fallback and are superseded whenever the
        # interval is positive: a count writes at whatever rate the batches turn, so one
        # number floods a fast run and starves a slow one, and it was 200 batches for every
        # family here. Two minutes bounds a day-long job at about 700 lines however fast its
        # loop runs, which is enough to see an epoch advance and small enough that nobody has
        # to page through it.
        "batch_log_every": 200,
        "eval_batch_log_every": 300,
        "log_interval_s": 120.0,
        "loss": loss,
        "device": resolved_device,
        "seed": seed,
        "out_dir": str(out_dir),
        "fraction": fraction,
        "holdout": holdout,
        "val_fraction": val_fraction,
        # Provenance: a row whose manifest_hash is absent or different was not
        # trained on the same people, and is not comparable to one that was.
        "manifest_hash": (manifest or {}).get("content_hash", ""),
        "manifest_path": manifest_path,
    }
    # C55: the inpainting contract for the forecasters the scaling slate trains. The certified
    # AI-READI and evaluation-excluded iLet pools join the MetaboNet windows, read whole and
    # shuffled every epoch, so each source is presented at its natural share; exposure is
    # written every epoch; and the full corrected-iLet pair is scored at every epoch and for
    # the selected best through the same submit path a submission uses.
    contract_kw: dict[str, object] = {}
    if (external_pool or ilet_pool or full_ilet_pair or gap_mode) and model_name not in CONTRACT_FAMILIES:
        raise typer.BadParameter(
            f"--external-pool, --ilet-pool and the full-iLet monitor are wired for "
            f"{', '.join(CONTRACT_FAMILIES)} only, not {model_name}")
    if model_name in CONTRACT_FAMILIES and (external_pool or ilet_pool or full_ilet_pair or gap_mode):
        from metabonet.forecast_contract import (
            POOL_FILL, FixedMode, ForecastFullIlet, MetaboNetGapWindows, ModeCoin, ModePair, PooledWindows,
            contract_hooks, load_pools, make_dual_val_metrics_fn,
        )

        known = tuple(getattr(train_ds, "known_future_channels", ()) or ())
        post_gap = (GAP_STEPS, post_gap_steps) if gap_mode else None
        if gap_mode:
            announced_idx = [list(train_ds.channels).index(c) for c in known]
            gap_idx = [list(train_ds.channels).index(c) for c in gap_covariates]
            blank = dict(gap_covariate_idx=gap_idx, announced_idx=announced_idx, horizon=horizon)
            wrap = dict(horizon=horizon, gap=GAP_STEPS, post=post_gap_steps, announced_idx=announced_idx,
                        gap_covariate_idx=gap_idx)
            train_ds = MetaboNetGapWindows(train_ds, **wrap)
            val_ds = MetaboNetGapWindows(val_ds, **wrap) if val_ds is not None else None
            test_ds = MetaboNetGapWindows(test_ds, **wrap) if test_ds is not None else None
        if external_pool or ilet_pool:
            channels = tuple(train_ds.channels)
            pools, pool_meta = load_pools(
                external_pool=external_pool, ilet_pool=ilet_pool, input_steps=lookback, horizon=horizon,
                stride=window_stride, channels=channels,
                scalers={c: getattr(train_ds, f"scaler_{c}") for c in channels},
                known_future_channels=known, post_gap=post_gap, min_input_steps=min_input_steps or None,
                gap_covariates=gap_covariates if gap_mode else ())
            train_ds = PooledWindows(train_ds, pools)
            cfg.update({"source_names": train_ds.source_names, "source_windows": train_ds.source_windows,
                        "source_pools": pool_meta, "pool_fill": POOL_FILL,
                        "source_share_rule": "natural: one shuffled full pass per epoch over every source",
                        "train_partitions": cfg["train_partitions"] + ","
                        + ",".join(n for n in ("ilet evaluation-excluded", "ai_readi train")
                                   if (n.startswith("ilet") and ilet_pool) or (n.startswith("ai") and external_pool))})
        coin = None
        if gap_mode and (val_ds is None or len(val_ds) == 0):
            # Selection on the worse mode needs validation windows of gap + post future steps;
            # without them the run would keep its last epoch and say nothing.
            raise ValueError(f"gap mode found no validation window {lookback} + {window_future} steps long; "
                             "worse-mode selection has nothing to read")
        if gap_mode:
            coin = train_ds = ModeCoin(train_ds, seed=seed, **blank)
            val_ds = ModePair(val_ds, **blank) if val_ds is not None else None
            test_ds = FixedMode(test_ds, forward=True, **blank) if test_ds is not None else None
            cfg.update({"post_gap_steps": post_gap_steps, "gap_steps": GAP_STEPS, "forward_fraction": 0.5,
                        "gap_mode": "post-gap glucose as a second token stream; half the windows each "
                                    "epoch withhold it (forward), chosen by a hash of seed, epoch and window",
                        "monitor": "selection_score",
                        "selection": "worse of forward and gap scored-horizon MARD, each over its first value"})
            if gap_covariates:
                cfg.update({"gap_covariates": list(gap_covariates),
                            "gap_covariates_rule": "read over the hidden span and after it in gap mode, as the "
                                                   "annual file keeps them; blanked in forecast mode except an "
                                                   "announced channel over the horizon"})
        full = (ForecastFullIlet(full_ilet_pair, kind=model_name, announced=known, device=resolved_device,
                                 gap={"past": lookback, "post": post_gap_steps, "gap_covariates": gap_covariates,
                                      "scalers": {c: getattr(train_ds, f"scaler_{c}") for c in train_ds.channels}}
                                 if gap_mode else None)
                if full_ilet_pair else None)
        if full is not None:
            cfg["full_ilet"] = full.meta
        else:
            cfg["full_ilet"] = "off (--no-full-ilet); only Anton can authorise an exception"
        epoch_end_fn, finish_fn = contract_hooks(dataset=train_ds, full_ilet=full, coin=coin)
        contract_kw = {"epoch_end_fn": epoch_end_fn, "finish_fn": finish_fn}
        if gap_mode:
            contract_kw["val_metrics_override"] = make_dual_val_metrics_fn(train_ds.scaler_glucose,
                                                                           out_dir / run_name)
    if not screen_dir:
        # Which parquet the windows came from, so the dashboard can flag a run that did not
        # train on the default corpus. A screen run reads its saved bank instead and never
        # opens `train_path`, so it records no train_parquet rather than a default one.
        cfg.update(train_data_provenance(train_path))
    if screen_info:
        cfg.update({"screen_dir": screen_dir, "screen_hash": screen_info["content_hash"],
                    "screen_config": screen_info["config"], "citras_metadata": citras_metadata,
                    "citras_metadata_schema": metadata_schema,
                    "metadata_lr": 1e-3, "screen_sampling": screen_info["sampling"]})
    if model_name == MODEL_GBM:
        from gbm_baselines.train_gbm import run_train_and_eval as run_gbm_train

        cfg.update(
            {"gbm_params": dict(gbm_params), "gbm_max_windows": gbm_max_windows}
        )
        run_gbm_train(
            train_ds, val_ds, test_ds, cfg, device, run_name, out_dir, echo=echo
        )
    elif model_name == MODEL_TABPFN:
        # An in-context model has no epoch and no optimizer, so it does not go
        # through the shared torch loop; a fine-tuned one runs upstream's loop
        # inside this call. Either way the run directory it writes is the one
        # every other family writes.
        from tabpfn_baselines.train_tabpfn import run_train_and_eval as run_tabpfn_train

        cfg.update(
            {
                "tabpfn_adapt": tabpfn_adapt,
                "tabpfn_steps": tabpfn_steps,
                "tabpfn_context_rows": tabpfn_context_rows,
                "tabpfn_context_mode": tabpfn_context_mode,
                "tabpfn_context_stride": tabpfn_context_stride,
                "tabpfn_max_windows": tabpfn_max_windows,
                "tabpfn_model_version": tabpfn_model_version,
                "tabpfn_target_space": tabpfn_target_space,
                "tabpfn_n_estimators": tabpfn_n_estimators,
                "tabpfn_query_chunk": tabpfn_query_chunk,
                "tabpfn_eval_windows": tabpfn_eval_windows,
                "tabpfn_finetune_step": tabpfn_finetune_step,
                "tabpfn_finetune_epochs": tabpfn_finetune_epochs,
                "tabpfn_finetune_chunk": tabpfn_finetune_chunk,
                "tabpfn_finetune_lr": tabpfn_finetune_lr,
                "tabpfn_epoch_timeout_seconds": tabpfn_epoch_timeout_seconds,
                "tabpfn_feature_set": tabpfn_feature_set,
            }
        )
        run_tabpfn_train(
            train_ds, val_ds, test_ds, cfg, device, run_name, out_dir, echo=echo
        )
    elif model_name == MODEL_NAIVE:
        from naive_baselines.naive_spec import NAIVE_SPEC

        cfg.update(
            {"naive_method": naive_method, "naive_slope_steps": naive_slope_steps}
        )
        model = NAIVE_SPEC.build_model(cfg, device)
        if echo:
            typer.echo(
                f"Naive baseline: {model.method} | "
                f"slope over last {model.slope_steps} steps "
                f"({model.slope_steps * 5} min) | "
                f"params={sum(p.numel() for p in model.parameters())}"
            )
            if epochs == 0:
                typer.echo(
                    "  --epochs 0: the analytic floor, evaluated untrained. "
                    "Use --epochs > 0 for its tuned counterpart."
                )
        run_sugar_one_train(
            model, train_ds, val_ds, test_ds, cfg, device, run_name, out_dir,
            family_spec=NAIVE_SPEC,
        )
    elif model_name == MODEL_SF:
        from sf_baselines.sf_spec import SF_SPEC

        cfg.update(
            {
                "sf_method": sf_method,
                "sf_n_jobs": sf_n_jobs,
                "sf_kwargs": dict(sf_kwargs),
            }
        )
        model = SF_SPEC.build_model(cfg, device)
        if echo:
            typer.echo(
                f"statsforecast baseline: {model.method} | "
                f"fitted per window over {model.input_steps} steps "
                f"({model.input_steps * 5} min) | n_jobs={model.n_jobs}"
            )
            typer.echo(
                "  A local model: it fits each window on the spot and keeps "
                "nothing. Expect minutes, not seconds, per eval pass."
            )
        run_sugar_one_train(
            model, train_ds, val_ds, test_ds, cfg, device, run_name, out_dir,
            family_spec=SF_SPEC,
        )
    elif model_name == MODEL_NF:
        from nf_baselines.nf_spec import NF_SPEC

        # `--nf-arch` accepts a comma-separated list, and a list is the reason this
        # branch looks different from every other family's. The NeuralForecast screens
        # are sub-GPU-hour runs on models of 14,809 to 2.8 M parameters, so launching
        # each one as its own job spends a whole A100 slot per arm and pays the corpus
        # load and windowing above once per arm. Fitting them in this one process
        # reuses `train_ds`/`val_ds`/`test_ds`, which were built before this branch and
        # are never mutated by training, so the windows are prepared once for the whole
        # list while the other slots stay free for the 24 h arms.
        #
        # What a list does NOT do is change what any single arm is. Each architecture
        # gets its own run directory, its own `cfg`, its own scalers and its own
        # `tuning_meta.json`, and is reseeded from `seed` immediately before its model
        # is built -- otherwise arm N's initialisation would depend on how many random
        # draws arms 1..N-1 happened to make, and the row would not be comparable with
        # the same arm launched on its own. An arm that raises is reported and skipped
        # rather than taking the rest of the list down with it.
        #
        # This is deliberately not `NeuralForecast(models=[...]).fit()`. That API also
        # fits sequentially (`core.py`: `for i, model in enumerate(self.models)`), and
        # it would take over the windowing, the manifest split, the scalers, the MARD
        # objective and `--monitor val_mard_60min` that this repo owns, so its rows
        # would not be readable against W16.3 or anything else on the board.
        archs = _split_nf_archs(nf_arch)
        failures: list[tuple[str, Exception]] = []
        for position, arch in enumerate(archs):
            if len(archs) > 1:
                arch_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                arch_run_name = reserve_run_dir(
                    out_dir, f"metabonet_{model_name}_{arch.lower()}_h{horizon}_{arch_ts}"
                )
                if echo:
                    typer.echo(
                        f"== NeuralForecast arm {position + 1} of {len(archs)}: {arch}"
                    )
            else:
                arch_run_name = reserve_run_dir(out_dir, run_name)
            # No reseeding here, and the reason is worth writing down rather than
            # rediscovering. An arm's initialisation must not depend on how many
            # random draws the arms before it in the list happened to make, or a
            # packed row could not be read against a control that was launched on
            # its own. That property already holds: the wrapper passes `--seed`
            # through as NeuralForecast's `random_seed` (`nf_model.py`), and
            # `BaseModel.__init__` calls `pl.seed_everything(self.random_seed,
            # workers=True)` (`neuralforecast/common/_base_model.py:244`), which
            # resets Python's, NumPy's and torch's global generators for every
            # architecture as it is built. So each arm starts from the same state
            # whatever its position. Reseeding here as well would be a no-op that
            # reads as if it were the mechanism, which is worse than nothing;
            # `test_a_packed_arm_is_the_same_run_as_that_arm_launched_alone` is
            # what actually holds the property down if NeuralForecast changes.
            arch_cfg = dict(cfg)
            arch_cfg.update({
                "nf_arch": arch,
                "nf_kwargs": dict(nf_kwargs),
                # Code item W24.B's declaration, written from what the run was given
                # rather than from the recipe's prose, so `submit` rebuilds the same
                # interface and the leaderboard row carries the same claim. Empty on
                # a past-only arm, which is every NeuralForecast row before W24.4.
                "future_channels": future_channels,
                "future_dropout": future_dropout,
                "future_cov": future_channels or FUTURE_NONE,
            })
            try:
                model = NF_SPEC.build_model(arch_cfg, device)
                # Recorded from the built model, not the flag: EXOGENOUS_HIST is a class
                # attribute, and an architecture that drops the channels is glucose-only
                # whatever the windows carried.
                arch_cfg["covariates"] = (
                    ",".join(model.hist_exog) if model.hist_exog else FUTURE_NONE
                )
                if echo:
                    typer.echo(
                        f"NeuralForecast: {model.arch} | "
                        f"hist_exog={list(model.hist_exog) or 'none (univariate)'} | "
                        f"params={sum(p.numel() for p in model.parameters()):,}"
                    )
                    if model.drops_covariates:
                        typer.echo(
                            f"Warning: {model.arch} has EXOGENOUS_HIST=False; basal, bolus "
                            "and carbs are dropped. The windows still carry them, the "
                            "architecture cannot read them."
                        )
                run_sugar_one_train(
                    model, train_ds, val_ds, test_ds, arch_cfg, device, arch_run_name,
                    out_dir, family_spec=NF_SPEC,
                )
            except Exception as exc:  # noqa: BLE001 - one bad arm must not sink the list
                if len(archs) == 1:
                    raise
                failures.append((arch, exc))
                typer.echo(f"NeuralForecast arm {arch} FAILED: {exc}", err=True)
                continue
            run_dirs.append(out_dir / arch_run_name)
            # Printed per arm and tagged with the architecture, because the wave script
            # pairs a run directory with the label it must submit and record it under,
            # and pairing by position breaks the moment one arm above raises.
            typer.echo(f"Run[{arch}]: {out_dir / arch_run_name}")
        if failures and not run_dirs:
            raise ValueError(
                "every NeuralForecast arm failed: "
                + "; ".join(f"{arch}: {exc}" for arch, exc in failures)
            )
        if failures:
            typer.echo(
                f"{len(failures)} of {len(archs)} NeuralForecast arms failed: "
                + ", ".join(arch for arch, _ in failures),
                err=True,
            )
        return run_dirs
    elif model_name == MODEL_CITRAS:
        # Fine-tune from released weights through the SAME trainer every other
        # family uses, so the row is comparable rather than merely present.
        from citras.citras_spec import CITRAS_SPEC

        from citras.citras_spec import count_trainable

        cfg.update({
            "citras_base_model": citras_base_model,
            # Never `or None`: an unpinned reload is a different model than the
            # one that was scored, and the None used to land in tuning_meta.json.
            "citras_revision": citras_revision or default_citras_revision(),
            "citras_covariates": citras_covariates,
            "citras_adapt": citras_adapt,
            "citras_lora_rank": citras_lora_rank,
            "covariates": PAST_CHANNELS if citras_covariates else FUTURE_NONE,
            # Both halves of the what-if declaration live in tuning_meta.json:
            # `future_channels` is what the model was actually given, and
            # `future_cov` is the string the leaderboard row must carry. `submit`
            # reads the first to rebuild the same interface, and a run whose row
            # disagrees with its own metadata is the failure this prevents.
            "future_channels": future_channels,
            "future_dropout": future_dropout,
            "future_cov": future_channels or FUTURE_NONE,
        })
        if not init_from:
            cfg["init"] = f"public:{citras_base_model}@{str(cfg['citras_revision'])[:8]}"
        model = CITRAS_SPEC.build_model(cfg, device)
        n_trainable, n_total = count_trainable(model)
        # Recorded, not merely printed: "did the adapter arm actually adapt less?"
        # is unanswerable from a leaderboard row without this number.
        cfg["trainable_params"] = n_trainable
        cfg["total_params"] = n_total
        if echo:
            typer.echo(
                f"CITRAS-FM: base={citras_base_model}@{cfg['citras_revision'][:8]} | "
                f"adapt={citras_adapt}"
                + (f" r={citras_lora_rank}" if citras_adapt == "lora" else "")
                + f" | trainable={n_trainable:,} of {n_total:,} "
                f"({100.0 * n_trainable / max(n_total, 1):.2f}%) | "
                f"covariates={citras_covariates}"
            )
        optimizer_factory = None
        if screen_info:
            from metabonet.covariate_screen import screen_optimizer

            optimizer_factory = screen_optimizer
        run_sugar_one_train(
            model, train_ds, val_ds, test_ds, cfg, device, run_name, out_dir,
            family_spec=CITRAS_SPEC,
            optimizer_factory=optimizer_factory,
        )
        if screen_info:
            from metabonet.covariate_screen import score_screen

            score_screen(model, val_ds, out_dir / run_name, device, batch_size)
    elif model_name == MODEL_T0:
        # Fine-tune t0 (t0-beta for every new arm) from its released weights through the
        # same trainer, so the row is comparable to CITRAS's rather than merely present.
        from t0_fm.t0_spec import T0_SPEC, count_trainable

        if t0_covariate_mode not in ("joint", "historical"):
            raise typer.BadParameter("--t0-covariate-mode must be joint or historical")
        if t0_covariate_mode == "historical" and not t0_covariates:
            raise typer.BadParameter("--t0-covariate-mode historical needs --t0-covariates")

        cfg.update({
            "t0_base_model": t0_base_model,
            # Never `or None`: an unpinned reload is a different model than the
            # one that was scored.
            "t0_revision": t0_revision or default_t0_revision(t0_base_model),
            "t0_covariates": t0_covariates,
            "t0_adapt": t0_adapt,
            "t0_lora_rank": t0_lora_rank,
            "t0_covariate_mode": t0_covariate_mode,
            "covariates": PAST_CHANNELS if t0_covariates else FUTURE_NONE,
        })
        if not init_from:
            cfg["init"] = f"public:{t0_base_model}@{str(cfg['t0_revision'])[:8]}"
        model = T0_SPEC.build_model(cfg, device)
        n_trainable, n_total = count_trainable(model)
        cfg["trainable_params"] = n_trainable
        cfg["total_params"] = n_total
        if echo:
            typer.echo(
                f"t0: base={t0_base_model}@{cfg['t0_revision'][:8]} | "
                f"adapt={t0_adapt}"
                + (f" r={t0_lora_rank}" if t0_adapt == "lora" else "")
                + f" | trainable={n_trainable:,} of {n_total:,} "
                f"({100.0 * n_trainable / max(n_total, 1):.2f}%) | "
                f"covariates={t0_covariates} ({t0_covariate_mode})"
            )
        run_sugar_one_train(
            model, train_ds, val_ds, test_ds, cfg, device, run_name, out_dir,
            family_spec=T0_SPEC, **contract_kw,
        )
    elif model_name == MODEL_CHRONOS:
        # Fine-tune Chronos-2 from its released weights through the same trainer
        # (plan code item C3). NOT upstream's `Chronos2Pipeline.fit`: that draws
        # random training origins per series and selects on horizon-averaged
        # pinball, the two things the manifest and `--monitor` exist to prevent.
        from chronos_fm.chronos_spec import CHRONOS_SPEC, count_trainable

        cfg.update({
            "chronos_base_model": chronos_base_model,
            # Never `or None`: an unpinned reload is a different model than the
            # one that was scored.
            "chronos_revision": chronos_revision
            or default_chronos_revision(chronos_base_model),
            "chronos_covariates": chronos_covariates,
            "chronos_adapt": chronos_adapt,
            "chronos_lora_rank": chronos_lora_rank,
            "covariates": PAST_CHANNELS if chronos_covariates else FUTURE_NONE,
        })
        if not init_from:
            cfg["init"] = f"public:{chronos_base_model}@{str(cfg['chronos_revision'])[:8]}"
        model = CHRONOS_SPEC.build_model(cfg, device)
        n_trainable, n_total = count_trainable(model)
        cfg["trainable_params"] = n_trainable
        cfg["total_params"] = n_total
        if echo:
            typer.echo(
                f"Chronos-2: base={chronos_base_model}@{cfg['chronos_revision'][:8]} | "
                f"adapt={chronos_adapt}"
                + (f" r={chronos_lora_rank}" if chronos_adapt == "lora" else "")
                + f" | trainable={n_trainable:,} of {n_total:,} "
                f"({100.0 * n_trainable / max(n_total, 1):.2f}%) | "
                f"covariates={chronos_covariates} (past-only, grouped variates)"
            )
        run_sugar_one_train(
            model, train_ds, val_ds, test_ds, cfg, device, run_name, out_dir,
            family_spec=CHRONOS_SPEC, **contract_kw,
        )
    elif model_name == MODEL_ZEUS:
        # Fine-tune Zeus (C57) from the pinned release, vendored as plain PyTorch in zeus_fm.model
        # because its own code imports packages this environment cannot hold. Glucose only.
        from zeus_fm.model import ZEUS_REPO, ZEUS_REVISION
        from zeus_fm.spec import ZEUS_SPEC

        cfg.update({"zeus_revision": ZEUS_REVISION, "covariates": FUTURE_NONE,
                    "covariates_note": "Zeus reads glucose only (input_dim 1); basal, bolus and carbs are unused"})
        if not init_from:
            cfg["init"] = f"public:{ZEUS_REPO}@{ZEUS_REVISION[:8]}"
        model = ZEUS_SPEC.build_model(cfg, device)
        cfg["trainable_params"] = cfg["total_params"] = sum(p.numel() for p in model.parameters())
        if echo:
            typer.echo(f"Zeus: {ZEUS_REPO}@{ZEUS_REVISION[:8]} | full fine-tune | "
                       f"params={cfg['total_params']:,} | glucose only")
        run_sugar_one_train(
            model, train_ds, val_ds, test_ds, cfg, device, run_name, out_dir,
            family_spec=ZEUS_SPEC, **contract_kw,
        )
    elif model_name == MODEL_TOTO:
        # Fine-tune Toto 2.0 (C58). Upstream ships no training code; the wrapper runs its own
        # forecast path with gradients, so training reads what serving reads. Needs the
        # unit-scaling overlay: uv run --with unit-scaling==0.3.5 (see toto_fm/vendor).
        from toto_fm.toto_spec import TOTO_SPEC, default_toto_revision, toto_model_id

        base = toto_model_id(toto_size)
        cfg.update({
            "toto_base_model": base,
            "toto_revision": toto_revision or default_toto_revision(base),
            "toto_covariates": toto_covariates,
            "covariates": PAST_CHANNELS if toto_covariates else FUTURE_NONE,
        })
        if not init_from:
            cfg["init"] = f"public:{base}@{str(cfg['toto_revision'])[:8]}"
        model = TOTO_SPEC.build_model(cfg, device)
        cfg["total_params"] = cfg["trainable_params"] = sum(p.numel() for p in model.parameters())
        if echo:
            typer.echo(f"Toto 2.0: base={base}@{str(cfg['toto_revision'])[:8]} | "
                       f"params={cfg['total_params']:,} | covariates={toto_covariates} (input-only variates)")
        run_sugar_one_train(
            model, train_ds, val_ds, test_ds, cfg, device, run_name, out_dir,
            family_spec=TOTO_SPEC, **contract_kw,
        )
    elif model_name == MODEL_KANMIXER:
        from kanmixer.kanmixer_spec import KANMIXER_SPEC

        cfg.update({
            "kanmixer_kwargs": dict(kanmixer_kwargs or {}),
            "kanmixer_reg_weight": kanmixer_reg_weight,
        })
        model = KANMIXER_SPEC.build_model(cfg, device)
        if echo:
            typer.echo(
                f"KANMixer: variant={model.variant} | "
                f"d_model={model.d_model} | "
                f"params={sum(p.numel() for p in model.parameters()):,}"
            )
        run_sugar_one_train(
            model, train_ds, val_ds, test_ds, cfg, device, run_name, out_dir,
            family_spec=KANMIXER_SPEC,
        )
    elif model_name == MODEL_CONV_TRANSFORMER:
        from conv_transformer.spec import CONV_TRANSFORMER_SPEC, parse_kernel_sizes

        # The three settings that tell an arm from its control travel in the run's own
        # metadata, so `submit` rebuilds exactly the variant that trained and the dashboard
        # can say which one a job is without reading its label.
        if future_dropout:
            raise ValueError(
                "--future-dropout is not implemented for ConvTransformer: this family's "
                "announced tokens carry an explicit was-it-given indicator, so an origin "
                "with nothing announced is already a case the model reads rather than a "
                "case it has to be trained towards by hiding announcements at random"
            )
        cfg.update({
            "conv_stem": conv_stem,
            "conv_encoder": conv_encoder,
            "conv_kernels": list(parse_kernel_sizes(conv_kernels)),
            # The declaration code item C9 asks for, written from what the run was
            # given rather than from the recipe's prose, so `submit` rebuilds the same
            # interface and the leaderboard row carries the same claim.
            "future_channels": future_channels,
            "future_dropout": future_dropout,
            "future_cov": future_channels or FUTURE_NONE,
            # The shortest history this run is required to forecast from. Zero, the
            # default, means the full context or nothing, which is what every row before
            # W27.4 was fitted and scored with.
            "min_input_steps": min_input_steps,
            # How that ragged history is drawn in training: per window, or once per batch with the
            # history sliced to it (2026-10-07). Absent from older runs, which drew per window.
            "ragged_crop": ragged_crop,
            # Steps of history per encoder token after the stem (2026-10-07); 1 is every earlier run.
            "history_patch": history_patch,
        })
        model = CONV_TRANSFORMER_SPEC.build_model(cfg, device)
        cfg["total_params"] = model.n_parameters()
        cfg["stem_parameter_delta"] = model.stem_parameter_delta()
        cfg["stem_receptive_field_steps"] = model.stem_receptive_field()
        if echo:
            typer.echo(
                f"ConvTransformer: stem={model.stem_kind} kernels={model.kernel_sizes} | "
                f"encoder={model.encoder_kind} | d_model={model.d_model} | "
                f"stem receptive field={model.stem_receptive_field()} steps | "
                f"params={model.n_parameters():,} "
                f"(+{model.stem_parameter_delta():,} over the pointwise control)"
            )
        run_sugar_one_train(
            model, train_ds, val_ds, test_ds, cfg, device, run_name, out_dir,
            family_spec=CONV_TRANSFORMER_SPEC, **contract_kw,
        )
    elif model_name == MODEL_JEPA_FORECASTER:
        from cf_jepa.forecaster_spec import JEPA_FORECASTER_SPEC
        from cf_jepa.train_forecaster import make_model as make_forecaster_model
        from cf_jepa.train_forecaster import (
            make_optimizer_and_scheduler as make_forecaster_optimizer,
        )

        enc_name = Path(jepa_init).name if jepa_init else ""
        pred_name = Path(jepa_predictor_init).name if jepa_predictor_init else ""
        if jepa_init and jepa_predictor_init:
            init_word = f"jepa:{enc_name}+{pred_name}"
        elif jepa_init:
            init_word = f"jepa:{enc_name}+random_predictor"
        else:
            init_word = "scratch"
        cfg.update(
            {
                "jepa_patch_size": jepa_patch_size,
                "jepa_embed_dim": jepa_embed_dim,
                "jepa_layers": jepa_layers,
                "jepa_heads": jepa_heads,
                "jepa_norm": jepa_norm,
                "jepa_lr": jepa_lr,
                "jepa_init": jepa_init,
                "jepa_predictor_init": jepa_predictor_init,
                "jepa_pred_lr": jepa_pred_lr,
                "freeze_jepa": freeze_jepa,
                "jepa_pred_dim": jepa_pred_dim,
                "jepa_pred_layers": jepa_pred_layers,
                "jepa_pred_heads": jepa_pred_heads,
                "jepa_pred_extra_layers": jepa_pred_extra_layers,
                "jepa_pred_total_layers": jepa_pred_layers + jepa_pred_extra_layers,
                "jepa_decoder": jepa_decoder,
                "jepa_decoder_hidden": jepa_decoder_hidden,
                "jepa_decoder_layers": jepa_decoder_layers,
                "jepa_anchor": jepa_anchor,
                "init": init_word,
                # The encoder and predictor were pretrained on glucose alone and the
                # decoder reads their latents, so the window's insulin and carbohydrate
                # channels are carried but never read.
                "covariates": FUTURE_NONE,
            }
        )
        model = make_forecaster_model(cfg, device)
        run_sugar_one_train(
            model, train_ds, val_ds, test_ds, cfg, device, run_name, out_dir,
            family_spec=JEPA_FORECASTER_SPEC,
            optimizer_factory=make_forecaster_optimizer,
        )
    elif model_name == MODEL_SUGAR_JEPA2:
        cfg.update(
            {
                "jepa_window": jepa_window,
                "jepa_patch_size": jepa_patch_size,
                "jepa_embed_dim": jepa_embed_dim,
                "jepa_layers": jepa_layers,
                "jepa_heads": jepa_heads,
                "jepa_norm": jepa_norm,
                "jepa_lr": jepa_lr,
                "jepa_init": jepa_init,
                "freeze_jepa": freeze_jepa,
                "init": f"jepa:{Path(jepa_init).name}" if jepa_init else "scratch",
            }
        )
        model = make_jepa2_model(cfg, device)
        run_jepa2_train(
            model, train_ds, val_ds, test_ds, cfg, device, run_name, out_dir
        )
    else:
        model = make_sugar_one_model(**_model_kwargs(cfg), device=device)
        run_sugar_one_train(
            model, train_ds, val_ds, test_ds, cfg, device, run_name, out_dir
        )
    return run_dirs or [out_dir / run_name]


def train(
    model: Annotated[
        str,
        typer.Option(
            "--model",
            help="nf | citras | conv_transformer | gbm | naive | sugar_one",
        ),
    ] = MODEL_NF,
    train_path: Annotated[
        Path,
        typer.Option("--train", help="Official MetaboNet train.parquet."),
    ] = DEFAULT_METABONET_TRAIN,
    out_dir: Annotated[
        Path,
        typer.Option("--out-dir", help="Run output root."),
    ] = DEFAULT_RUNS_ROOT / "metabonet",
    device_name: Annotated[
        str,
        typer.Option("--device", help="auto | cuda | cuda:0 | cuda:1 | cpu | mps."),
    ] = "auto",
    smoke: Annotated[
        bool,
        typer.Option(
            "--smoke",
            help="1% of subjects, 1 epoch, stride 6 (30 min). Does not change architecture.",
        ),
    ] = False,
    fraction: Annotated[
        float,
        typer.Option("--fraction", help="Fraction of subjects to keep (1 = all)."),
    ] = 1.0,
    epochs: Annotated[int, typer.Option("--epochs")] = 30,
    stride: Annotated[
        int,
        typer.Option("--stride", help="Window stride in 5-min steps (6 = 30 min)."),
    ] = 1,
    val_stride: Annotated[
        int,
        typer.Option(
            "--val-stride",
            help=(
                "Stride of the validation and test windows, in 5-min steps. 0 (the "
                "default) means the same as --stride. Set it when training at a denser "
                "stride than the screen's 6: a stride-1 pass over the training pool is "
                "an augmentation, but validating at stride 1 walks six times the windows "
                "for a metric that does not move, and it takes the validation numbers "
                "off the grid every other run was read on."
            ),
        ),
    ] = 0,
    seed: Annotated[int, typer.Option("--seed")] = 42,
    loss: Annotated[
        str,
        typer.Option(
            "--loss",
            help=(
                f"{' | '.join(TRAIN_LOSS_NAMES)} (default mse; dts_a is a last-step hinge). "
                "The board scores MARD, and mse is not it: training on mard measured "
                "-1.1 MARD across NHITS, NBEATSx and SugarOne, and cut seed-to-seed "
                "spread from 0.16 to 0.01. Derived from TRAIN_LOSS_NAMES so this list "
                "cannot drift from what is accepted."
            ),
        ),
    ] = LOSS_MSE,
    holdout: Annotated[
        float,
        typer.Option("--holdout", help="Last fraction of each user → test (0 disables)."),
    ] = DEFAULT_HOLDOUT_FRACTION,
    val_fraction: Annotated[
        float,
        typer.Option("--val-fraction", help="Last fraction of remaining train → val."),
    ] = DEFAULT_VAL_FRACTION,
    batch_size: Annotated[int, typer.Option("--batch-size")] = 256,
    grad_accum_steps: Annotated[
        int,
        typer.Option(
            "--grad-accum-steps",
            help=(
                "Split each --batch-size batch into this many micro-batches and step the "
                "optimizer once per batch, so an arm that runs out of memory keeps its matched "
                "batch. Must divide --batch-size. Only the shared loop's families take it."
            ),
        ),
    ] = 1,
    input_steps: Annotated[int, typer.Option("--input-steps")] = 128,
    horizon: Annotated[
        int,
        typer.Option(
            "--horizon",
            envvar="METABONET_TRAIN_HORIZON",
            help=(
                "Forecast head length in 5-minute STEPS, not minutes: "
                "12 = 60 min, 24 = 120 min. A 24-step head lets "
                "`metabonet submit --horizon 120` fill pred_120 as well."
            ),
        ),
    ] = 12,
    d_model: Annotated[int, typer.Option("--d-model")] = 32,
    n_heads: Annotated[int, typer.Option("--n-heads")] = 8,
    n_blocks: Annotated[int, typer.Option("--n-blocks")] = 5,
    ff_units: Annotated[int, typer.Option("--ff-units")] = 128,
    dropout: Annotated[float, typer.Option("--dropout")] = 0.1,
    lr: Annotated[float, typer.Option("--lr")] = 4e-4,
    weight_decay: Annotated[float, typer.Option("--weight-decay")] = 3e-5,
    patience: Annotated[int, typer.Option("--patience")] = 5,
    precision: Annotated[str, typer.Option("--precision")] = "bf16",
    num_workers: Annotated[int, typer.Option("--num-workers")] = 0,
    jepa_window: Annotated[int, typer.Option("--jepa-window")] = 288,
    jepa_patch_size: Annotated[int, typer.Option("--jepa-patch-size")] = 8,
    jepa_embed_dim: Annotated[int, typer.Option("--jepa-embed-dim")] = 96,
    jepa_layers: Annotated[int, typer.Option("--jepa-layers")] = 3,
    jepa_heads: Annotated[int, typer.Option("--jepa-heads")] = 6,
    jepa_norm: Annotated[str, typer.Option("--jepa-norm")] = "instance",
    jepa_lr: Annotated[float, typer.Option("--jepa-lr")] = 4e-5,
    jepa_init: Annotated[
        str,
        typer.Option(
            "--jepa-init",
            help="Pretrained encoder.pt. DEFAULTS TO THE jepa-288 FIXTURE, so omitting this "
            "flag gives a PRETRAINED model, not a random one. Use --no-jepa-init for the "
            "no-pretraining control.",
        ),
    ] = str(DEFAULT_JEPA_288_ENCODER),
    no_jepa_init: Annotated[
        bool,
        typer.Option(
            "--no-jepa-init",
            help="Random encoder: the no-pretraining control. Overrides --jepa-init.",
        ),
    ] = False,
    freeze_jepa: Annotated[bool, typer.Option("--freeze-jepa/--no-freeze-jepa")] = False,
    # --- jepa_forecaster: the pretrained predictor comes along, and a decoder is added -----
    jepa_predictor_init: Annotated[
        str,
        typer.Option(
            "--jepa-predictor-init",
            help="jepa_forecaster only: predictor_best.pt from the same pretraining run as "
            "--jepa-init. Required with --jepa-init unless --jepa-random-predictor says the "
            "random-predictor ablation is intended.",
        ),
    ] = "",
    jepa_random_predictor: Annotated[
        bool,
        typer.Option(
            "--jepa-random-predictor",
            help="jepa_forecaster only: pretrained encoder, random predictor (an ablation). "
            "Without it, --jepa-init and no --jepa-predictor-init is refused.",
        ),
    ] = False,
    jepa_pred_dim: Annotated[int, typer.Option("--jepa-pred-dim", help="jepa_forecaster: predictor width (0 = embed_dim // 2, the pretrain default).")] = 0,
    jepa_pred_layers: Annotated[int, typer.Option("--jepa-pred-layers", help="jepa_forecaster: predictor blocks; must equal the pretrain's.")] = 2,
    jepa_pred_heads: Annotated[int, typer.Option("--jepa-pred-heads", help="jepa_forecaster: predictor heads; must equal the pretrain's.")] = 4,
    jepa_pred_extra_layers: Annotated[int, typer.Option("--jepa-pred-extra-layers", min=0, help="jepa_forecaster: append identity-initialised blocks after the pretrained predictor blocks; keeps the initial rollout and trains every block at the predictor's rate.")] = 0,
    jepa_pred_lr: Annotated[float, typer.Option("--jepa-pred-lr", min=0.0, help="jepa_forecaster: learning rate for the predictor alone, leaving the encoder on --jepa-lr. 0 keeps both in one group at --jepa-lr, which is right for a predictor loaded from a pretrain and wrong for one built fresh by --jepa-random-predictor: a rate chosen to nudge pretrained weights barely trains a random one.")] = 0.0,
    jepa_decoder: Annotated[str, typer.Option("--jepa-decoder", help="jepa_forecaster: latent-to-glucose decoder: linear | mlp | attn.")] = "mlp",
    jepa_decoder_hidden: Annotated[int, typer.Option("--jepa-decoder-hidden", help="jepa_forecaster: hidden width of the mlp decoder.")] = 256,
    jepa_decoder_layers: Annotated[int, typer.Option("--jepa-decoder-layers", help="jepa_forecaster: attention blocks of the attn decoder.")] = 2,
    jepa_anchor: Annotated[bool, typer.Option("--jepa-anchor/--no-jepa-anchor", help="jepa_forecaster: add the decoded departure to the last observed value (default) or decode the level outright.")] = True,
    nf_arch: Annotated[
        str,
        typer.Option(
            "--nf-arch",
            help=(
                "NeuralForecast architecture for --model nf (NHITS, NBEATSx, "
                "TiDE, TFT, PatchTST, ...). NeuralForecast ships no pretrained "
                "weights; the architecture is trained from scratch here. "
                "Accepts a comma-separated list (--nf-arch TFT,BiTCN,MLP), which "
                "fits each architecture in turn over one prepared dataset: the "
                "corpus is loaded and windowed once for the whole list instead of "
                "once per arm, and one GPU carries the list instead of one per arm. "
                "Each architecture still gets its own run directory, scalers and "
                "tuning_meta.json, and is reseeded from --seed before it is built, "
                "so a packed arm is comparable with the same arm launched alone."
            ),
        ),
    ] = DEFAULT_NF_ARCH,
    nf_kwargs: Annotated[
        str,
        typer.Option(
            "--nf-kwargs",
            help='JSON of architecture hyperparameters, e.g. \'{"dropout_prob_theta": 0.1}\'.',
        ),
    ] = "",
    naive_method: Annotated[
        str,
        typer.Option(
            "--naive-method",
            help=(
                "Closed-form baseline for --model naive: persistence | "
                "linear_trend | damped_trend. Pair with --epochs 0 for the "
                "untrained floor, or --epochs > 0 to tune its three scalars."
            ),
        ),
    ] = DEFAULT_NAIVE_METHOD,
    naive_slope_steps: Annotated[
        int,
        typer.Option(
            "--naive-slope-steps",
            help="Steps of recent history the slope is fitted over (6 = 30 min).",
        ),
    ] = DEFAULT_SLOPE_STEPS,
    sf_method: Annotated[
        str,
        typer.Option(
            "--sf-method",
            help="Removed. statsforecast is not part of this tree.",
        ),
    ] = "theta",
    sf_n_jobs: Annotated[
        int,
        typer.Option(
            "--sf-n-jobs",
            help=(
                "Worker processes fitting windows in parallel. -1 uses every "
                "core, 1 stays serial."
            ),
        ),
    ] = 1,
    sf_kwargs: Annotated[
        str,
        typer.Option(
            "--sf-kwargs",
            help='JSON of estimator arguments, e.g. \'{"order": [2, 1, 2]}\'.',
        ),
    ] = "",
    gbm_kwargs: Annotated[
        str,
        typer.Option(
            "--gbm-kwargs",
            help='JSON of LightGBM hyperparameters, e.g. \'{"num_leaves": 127}\'.',
        ),
    ] = "",
    gbm_max_windows: Annotated[
        int,
        typer.Option(
            "--gbm-max-windows",
            help=(
                "Cap on fitted windows; LightGBM needs the design matrix in "
                "memory. 0 disables the cap."
            ),
        ),
    ] = DEFAULT_MAX_WINDOWS,
    tabpfn_adapt: Annotated[
        str,
        typer.Option(
            "--tabpfn-adapt",
            help=(
                "incontext = no training at all, the model is its context; "
                "finetune = adapt the backbone with upstream's loop first."
            ),
        ),
    ] = "incontext",
    tabpfn_steps: Annotated[
        str,
        typer.Option(
            "--tabpfn-steps",
            help=(
                "Horizon steps to fit: 'board' (6,12,18,24 = the four scored "
                "columns), 'all', or a comma-separated list. A TabPFN call is "
                "paid per step, so fitting steps nobody scores costs wall-clock "
                "for no number."
            ),
        ),
    ] = "board",
    tabpfn_context_rows: Annotated[
        int,
        typer.Option(
            "--tabpfn-context-rows",
            help=(
                "Labelled rows handed to TabPFN as its context -- the model's "
                "entire view of the corpus. Cost grows faster than linearly "
                "above 10,000."
            ),
        ),
    ] = 4_000,
    tabpfn_context_mode: Annotated[
        str,
        typer.Option(
            "--tabpfn-context-mode",
            help=(
                "pool = one context sampled from the training pool, which makes "
                "this an exact one-factor swap of the gradient-boosting row; "
                "subject = at submission time each person gets their own labelled "
                "history as context, strictly causal, which is what tests "
                "subject-level adaptation. Recorded in the run metadata and read "
                "back by `metabonet submit`, never re-chosen there."
            ),
        ),
    ] = "pool",
    tabpfn_context_stride: Annotated[
        int,
        typer.Option(
            "--tabpfn-context-stride",
            help="Origin stride when building a per-subject context (subject mode only).",
        ),
    ] = 1,
    tabpfn_max_windows: Annotated[
        int,
        typer.Option(
            "--tabpfn-max-windows",
            help="Windows drawn from the pool before the context is sampled out of them.",
        ),
    ] = 200_000,
    tabpfn_model_version: Annotated[
        str,
        typer.Option(
            "--tabpfn-model-version",
            help=(
                "Checkpoint version. v3.5 is the current generation and the "
                "default here as it is upstream. Any version runs on a compute "
                "node once slurm/prepare_tabpfn_weights.sh has staged its file; "
                "what a later version will not do is download itself unattended, "
                "because upstream accepts its licence in a browser inside the "
                "download path. Choose v2 when the question is contamination: its "
                "prior is published synthetic structural-causal data and no later "
                "prior is documented."
            ),
        ),
    ] = "v3.5",
    tabpfn_target_space: Annotated[
        str,
        typer.Option(
            "--tabpfn-target-space",
            help=(
                "delta = predict the change from the last observed glucose, which "
                "matches the gradient-boosting control exactly; log_ratio = predict "
                "the log change, where an absolute error is a relative error and "
                "the fine-tune's loss becomes the metric the board scores."
            ),
        ),
    ] = "delta",
    tabpfn_n_estimators: Annotated[
        int,
        typer.Option(
            "--tabpfn-n-estimators",
            help="Ensemble members per prediction; cost is linear in this.",
        ),
    ] = 4,
    tabpfn_query_chunk: Annotated[
        int,
        typer.Option(
            "--tabpfn-query-chunk",
            help="Query rows per call. The context is re-read every call, so larger amortises it.",
        ),
    ] = 8192,
    tabpfn_eval_windows: Annotated[
        int,
        typer.Option(
            "--tabpfn-eval-windows",
            help="Cap on windows scored per split after fitting. 0 disables the cap.",
        ),
    ] = 20_000,
    tabpfn_finetune_step: Annotated[
        int,
        typer.Option(
            "--tabpfn-finetune-step",
            help=(
                "Which horizon step the backbone is adapted on (0 = the middle of "
                "--tabpfn-steps). The adapted weights are then used by every step."
            ),
        ),
    ] = 0,
    tabpfn_finetune_epochs: Annotated[
        int,
        typer.Option("--tabpfn-finetune-epochs", help="Epochs for --tabpfn-adapt finetune."),
    ] = 30,
    tabpfn_finetune_chunk: Annotated[
        int,
        typer.Option(
            "--tabpfn-finetune-chunk",
            help=(
                "Rows per fine-tuning chunk (context plus query). Upstream's "
                "default of 50,000 needs far more than a 16 GB card; 5,000 fits."
            ),
        ),
    ] = 5_000,
    tabpfn_finetune_lr: Annotated[
        float,
        typer.Option("--tabpfn-finetune-lr", help="AdamW learning rate for the fine-tune."),
    ] = 1e-5,
    tabpfn_epoch_timeout_seconds: Annotated[
        float,
        typer.Option("--tabpfn-epoch-timeout-seconds", min=0,
                     help="Hard stop without a completed fine-tuning epoch, including validation; 0 disables. Setup counts towards epoch one."),
    ] = 0,
    tabpfn_feature_set: Annotated[
        str,
        typer.Option("--tabpfn-feature-set", help="legacy | long_history_v1 (adds 6/12/24/48/72 h historical summaries)."),
    ] = "legacy",
    citras_base_model: Annotated[
        str,
        typer.Option("--citras-base-model", help="Starting weights for --model citras."),
    ] = "hitachi-nlp/citras-fm",
    citras_revision: Annotated[
        str,
        typer.Option("--citras-revision", help="Pin the base weights revision."),
    ] = "",  # empty means "the pin"; see default_citras_revision()
    citras_covariates: Annotated[
        bool,
        typer.Option("--citras-covariates/--no-citras-covariates",
                     help="Feed basal/bolus/carbs as PAST-ONLY covariates."),
    ] = False,
    screen_dir: Annotated[
        str, typer.Option("--screen-dir", help="Read frozen CITRAS windows from a covariate-screen Parquet bundle."),
    ] = "",
    citras_metadata: Annotated[
        str, typer.Option("--citras-metadata", help="Metadata group for --screen-dir: none | delivery | personal | all."),
    ] = "none",
    future_channels: Annotated[
        str,
        typer.Option(
            "--future-channels",
            help=(
                "Channels the model is told over the HORIZON as well as the past, "
                "comma-separated, e.g. 'carbs'. Empty (the default) is past-only, "
                "which is how every recorded row was produced. The board permits "
                "conditioning on announced input and asks that the submission "
                "declare it, so this list is written into the run's metadata and "
                "must be recorded in the row's --future-cov. Glucose is refused."
            ),
        ),
    ] = "",
    future_dropout: Annotated[
        float,
        typer.Option(
            "--future-dropout",
            help=(
                "Fraction of training windows whose announced horizon is hidden, "
                "so the model also works on the origins where nobody announced "
                "anything -- measured at 68.5 percent of scored origins for carbs. "
                "Ignored unless --future-channels names something. The default is 0: "
                "an arm is trained on exactly the block it was given, and hiding part "
                "of the input is an explicit choice the run records, the way naming "
                "the channels is. Set it deliberately when an arm has to degrade to "
                "the past-only case, and read the arm's number with the value in mind "
                "-- at 0 the model has never seen an all-missing block, which is what "
                "an origin with no declared meal looks like at inference."
            ),
        ),
    ] = 0.0,
    citras_adapt: Annotated[
        str,
        typer.Option(
            "--citras-adapt",
            help=(
                "How much of CITRAS-FM to fit: full | lora | frozen "
                "(frozen trains the forecast head alone)."
            ),
        ),
    ] = CITRAS_ADAPT_DEFAULT,
    citras_lora_rank: Annotated[
        int,
        typer.Option("--citras-lora-rank", help="LoRA rank for --citras-adapt lora."),
    ] = 8,
    t0_base_model: Annotated[
        str,
        typer.Option("--t0-base-model", help="Starting weights for --model t0."),
    ] = "theforecastingcompany/t0-alpha",
    t0_revision: Annotated[
        str,
        typer.Option("--t0-revision", help="Pin the base weights revision."),
    ] = "",  # empty means "the pin"; see default_t0_revision()
    t0_covariates: Annotated[
        bool,
        typer.Option("--t0-covariates/--no-t0-covariates",
                     help="Feed basal/bolus/carbs as PAST-ONLY grouped variates."),
    ] = False,
    t0_adapt: Annotated[
        str,
        typer.Option(
            "--t0-adapt",
            help=(
                "How much of t0 to fit: lora (default, upstream's recipe) | "
                "full | frozen (frozen trains the patch decoder alone)."
            ),
        ),
    ] = T0_ADAPT_DEFAULT,
    t0_lora_rank: Annotated[
        int,
        typer.Option("--t0-lora-rank", help="LoRA rank for --t0-adapt lora."),
    ] = 8,
    t0_covariate_mode: Annotated[
        str,
        typer.Option(
            "--t0-covariate-mode",
            help=(
                "With --t0-covariates: joint (treatments are forecast targets too; every run "
                "before C55) | historical (treatments are observed history, only glucose is "
                "forecast; the scaling slate's t0-beta arms)."
            ),
        ),
    ] = "joint",
    external_pool: Annotated[
        Path | None,
        typer.Option("--external-pool", help=(
            "C55: the certified AI-READI train pool, added to the MetaboNet windows "
            "(conv_transformer, chronos, t0).")),
    ] = None,
    ilet_pool: Annotated[
        Path | None,
        typer.Option("--ilet-pool", help=(
            "C55: the certified evaluation-excluded iLet pool (C47), added to the MetaboNet "
            "windows (conv_transformer, chronos, t0).")),
    ] = None,
    full_ilet: Annotated[
        bool,
        typer.Option("--full-ilet/--no-full-ilet", help=(
            "C55: score the full corrected-iLet pair at every epoch and for the selected best "
            "(conv_transformer, chronos, t0). On by default; a missing pair is an error. Only "
            "Anton can authorise --no-full-ilet for an experiment.")),
    ] = True,
    gap_mode: Annotated[
        bool,
        typer.Option("--gap-mode", help=(
            "C55, conv_transformer and chronos: train in both modes. Half the windows each epoch "
            "also see the glucose observed after a four-hour hidden span (--post-gap-steps of it); "
            "the checkpoint is selected on the worse of the two modes.")),
    ] = False,
    post_gap_steps: Annotated[
        int,
        typer.Option("--post-gap-steps", help="With --gap-mode: steps of glucose read after the hidden span."),
    ] = 48,
    gap_covariates: Annotated[
        str,
        typer.Option("--gap-covariates", help=(
            "With --gap-mode, conv_transformer and chronos: comma-separated covariates (basal, bolus, "
            "carbs) read over the hidden span and after it in gap mode, as the annual file keeps them. "
            "Forecast-mode windows never see them. Empty, the default, is every run before 2026-10-07.")),
    ] = "",
    ragged_crop: Annotated[
        str,
        typer.Option("--ragged-crop", help=(
            "ConvTransformer with --min-input-steps: draw the random history length per window "
            "(window, the default and every earlier run) or once per batch and slice the history "
            "to it (batch), which skips the masked padding instead of computing it.")),
    ] = "window",
    history_patch: Annotated[
        int,
        typer.Option("--history-patch", help=(
            "ConvTransformer: steps of history per encoder token after the stem; 6 is a token every "
            "30 minutes and 12 one an hour, which cuts attention cost by the square of it for long "
            "histories. 1, the default, is every earlier run.")),
    ] = 1,
    chronos_base_model: Annotated[
        str,
        typer.Option(
            "--chronos-base-model",
            help=(
                "Starting weights for --model chronos: autogluon/chronos-2-small "
                "(28M, default) or amazon/chronos-2 (120M)."
            ),
        ),
    ] = "autogluon/chronos-2-small",
    chronos_revision: Annotated[
        str,
        typer.Option("--chronos-revision", help="Pin the base weights revision."),
    ] = "",  # empty means "the pin for that repo"; see default_chronos_revision()
    chronos_covariates: Annotated[
        bool,
        typer.Option("--chronos-covariates/--no-chronos-covariates",
                     help="Feed basal/bolus/carbs as PAST-ONLY grouped variates."),
    ] = False,
    chronos_adapt: Annotated[
        str,
        typer.Option(
            "--chronos-adapt",
            help="How much of Chronos-2 to fit: full (default) | lora.",
        ),
    ] = CHRONOS_ADAPT_DEFAULT,
    chronos_lora_rank: Annotated[
        int,
        typer.Option("--chronos-lora-rank", help="LoRA rank for --chronos-adapt lora."),
    ] = 8,
    toto_size: Annotated[
        str,
        typer.Option("--toto-size", help="Toto 2.0 checkpoint for --model toto: 4m | 22m | 313m | 1B (C58)."),
    ] = "22m",
    toto_revision: Annotated[
        str,
        typer.Option("--toto-revision", help="Pin the Toto 2.0 weights revision; empty means the pinned one."),
    ] = "",
    toto_covariates: Annotated[
        bool,
        typer.Option("--toto-covariates/--no-toto-covariates",
                     help="Basal, bolus and carbs as input-only variates of the window's group."),
    ] = False,
    monitor: Annotated[
        str,
        typer.Option(
            "--monitor",
            help=(
                "What the best checkpoint and early stopping watch: "
                "val_loss (default) | val_mard_60min | val_dts_a_60min. "
                "val_loss averages every output step, so at --horizon 24 it is "
                "dominated by the 120-minute tail and can plateau while the "
                "scored 60-minute endpoint is still improving."
            ),
        ),
    ] = "val_loss",
    loss_endpoint_min: Annotated[
        int,
        typer.Option(
            "--loss-endpoint-min",
            help=(
                "Apply --loss at ONE horizon step, given in minutes (60 = the "
                "scored endpoint, output index 11). 0 averages the whole head, "
                "which is the historical default."
            ),
        ),
    ] = 0,
    kanmixer_kwargs: Annotated[
        str,
        typer.Option(
            "--kanmixer-kwargs",
            help=(
                'JSON of KANMixer hyperparameters, e.g. '
                '\'{"variant": "bspline", "grid_size": 10, "down_sampling_layers": 2}\'.'
            ),
        ),
    ] = "",
    kanmixer_reg_weight: Annotated[
        float,
        typer.Option(
            "--kanmixer-reg-weight",
            help=(
                "Weight of KAN spline regularization loss (0 disables). The raw "
                "penalty scales with model size; 1e-5 keeps it near parity with "
                "the task MSE rather than swamping it."
            ),
        ),
    ] = 1e-5,
    min_input_steps: Annotated[
        int,
        typer.Option(
            "--min-input-steps",
            help=(
                "ConvTransformer only. The shortest history, in 5-minute STEPS, this run "
                "must be able to forecast from. 0, the default, means the full "
                "--input-steps window or nothing, which is how every recorded row was "
                "fitted and scored: an origin without a complete window falls back to "
                "persistence in `submit`. Set it on a long-context arm, where a fifth of "
                "the live origins have no full window: each training window's history is "
                "then truncated at random to a length between this floor and the full "
                "context, and `submit` hands the model the short history it does have, "
                "left-padded, instead of giving up on the origin. 288 is 24 h, the span "
                "the board effectively guarantees."
            ),
        ),
    ] = 0,
    conv_stem: Annotated[
        str,
        typer.Option(
            "--conv-stem",
            help=(
                "ConvTransformer only. multiscale (the arm: parallel causal depthwise "
                "temporal convolutions at --conv-kernels widths in two residual blocks) | "
                "pointwise (the control: the same blocks with every kernel of width one) | "
                "none (the plain-transformer reference). docs/metabonet/models/CNN_TRANSFORMER.md."
            ),
        ),
    ] = "multiscale",
    conv_encoder: Annotated[
        str,
        typer.Option(
            "--conv-encoder",
            help=(
                "ConvTransformer only. transformer (three pre-norm encoder layers) | none "
                "(the CNN-only diagnostic: the stem feeds the last-plus-mean head directly)."
            ),
        ),
    ] = "transformer",
    conv_kernels: Annotated[
        str,
        typer.Option(
            "--conv-kernels",
            help=(
                "ConvTransformer only. Comma-separated depthwise kernel widths in 5-minute "
                "steps; default 3,7,13,37 spans 10, 30, 60 and 180 minutes. The pointwise "
                "control keeps the branch count and sets every width to one."
            ),
        ),
    ] = "",
    compile_mode: Annotated[
        str,
        typer.Option(
            "--compile-mode",
            help=(
                "torch.compile mode: none | default | reduce-overhead | "
                "max-autotune. Worth enabling for elementwise-heavy families "
                "such as kanmixer, where fusion is a large win."
            ),
        ),
    ] = "none",
    init_from: Annotated[
        str,
        typer.Option(
            "--init-from",
            help=(
                "One of OUR run directories: its best_model.pt becomes the starting "
                "weights, loaded strictly before training. The finalist refit "
                "(METHODOLOGY §4) warm-starts this way. Recorded as init=run:<dir>."
            ),
        ),
    ] = "",
    resume_from: Annotated[
        str,
        typer.Option(
            "--resume-from",
            help=(
                "A last_checkpoint.pt written by an earlier job of THIS arm: the run "
                "carries on from the epoch after the one it records, with the optimizer, "
                "the learning-rate schedule and the early-stopping counter restored. This "
                "is how a paused arm is taken up again (AGENTS.md, class 2b). Pass the "
                "same recipe the run was launched under; it is not --init-from, which "
                "loads weights alone and starts a new run at epoch 1."
            ),
        ),
    ] = "",
    refit: Annotated[
        bool,
        typer.Option(
            "--refit",
            help=(
                "Train on fit + tune_known (the fitted people's later time) and validate "
                "on tune_new (the held-out people) every epoch, with early stopping and "
                "checkpoint selection as usual. Needs --manifest. The final step for a "
                "finalist, never a screen."
            ),
        ),
    ] = False,
    manifest: Annotated[
        str,
        typer.Option(
            "--manifest",
            help=(
                "manifest_v1 path. Supersedes --fraction / --holdout / "
                "--val-fraction: the split comes from the manifest, and its "
                "hash is recorded so runs are comparable. Build it with "
                "`glucose metabonet manifest build`."
            ),
        ),
    ] = "",
    source: Annotated[
        list[str],
        typer.Option("--source", help="Keep only these source_file values."),
    ] = [],
) -> None:
    """Train a competition starting-point model on MetaboNet train.parquet."""
    model_name = model.strip().lower().replace("-", "_")
    parsed_nf_kwargs: dict[str, object] = {}
    if nf_kwargs.strip():
        try:
            parsed_nf_kwargs = json.loads(nf_kwargs)
        except json.JSONDecodeError as exc:
            typer.echo(f"Error: --nf-kwargs is not valid JSON: {exc}", err=True)
            raise typer.Exit(1) from exc
        if not isinstance(parsed_nf_kwargs, dict):
            typer.echo("Error: --nf-kwargs must be a JSON object.", err=True)
            raise typer.Exit(1)
    if model_name not in TRAIN_MODEL_NAMES:
        typer.echo(
            f"Error: --model must be {' | '.join(TRAIN_MODEL_NAMES)}, got {model!r}.",
            err=True,
        )
        raise typer.Exit(1)
    if grad_accum_steps != 1:
        # Accumulation lives in the shared loop (sugar_one.train_one_epoch); SugarJepa2 has
        # its own loop and naive / sf / gbm take no optimizer steps, so the flag would be
        # accepted and silently do nothing there.
        if model_name not in INIT_FROM_FAMILIES:
            typer.echo(
                f"Error: --grad-accum-steps is supported for "
                f"{', '.join(sorted(INIT_FROM_FAMILIES))}, not {model_name}.",
                err=True,
            )
            raise typer.Exit(1)
        if grad_accum_steps < 1 or batch_size % grad_accum_steps:
            typer.echo(
                f"Error: --grad-accum-steps {grad_accum_steps} must be >= 1 and divide "
                f"--batch-size {batch_size}.",
                err=True,
            )
            raise typer.Exit(1)
    normalized_loss = loss.strip().lower().replace("-", "_")
    if normalized_loss not in TRAIN_LOSS_NAMES:
        typer.echo(
            f"Error: --loss must be one of {', '.join(TRAIN_LOSS_NAMES)}.",
            err=True,
        )
        raise typer.Exit(1)
    parsed_gbm_kwargs: dict[str, object] = {}
    if gbm_kwargs.strip():
        try:
            parsed_gbm_kwargs = json.loads(gbm_kwargs)
        except json.JSONDecodeError as exc:
            typer.echo(f"Error: --gbm-kwargs is not valid JSON: {exc}", err=True)
            raise typer.Exit(1) from exc
        if not isinstance(parsed_gbm_kwargs, dict):
            typer.echo("Error: --gbm-kwargs must be a JSON object.", err=True)
            raise typer.Exit(1)
    parsed_sf_kwargs: dict[str, object] = {}
    if sf_kwargs.strip():
        try:
            parsed_sf_kwargs = json.loads(sf_kwargs)
        except json.JSONDecodeError as exc:
            typer.echo(f"Error: --sf-kwargs is not valid JSON: {exc}", err=True)
            raise typer.Exit(1) from exc
        if not isinstance(parsed_sf_kwargs, dict):
            typer.echo("Error: --sf-kwargs must be a JSON object.", err=True)
            raise typer.Exit(1)
    normalized_sf_method = sf_method
    if model_name == MODEL_SF:
        try:
            normalized_sf_method = normalize_sf_method(sf_method)
        except ValueError as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(1) from exc
    parsed_kanmixer_kwargs: dict[str, object] = {}
    if kanmixer_kwargs.strip():
        try:
            parsed_kanmixer_kwargs = json.loads(kanmixer_kwargs)
        except json.JSONDecodeError as exc:
            typer.echo(f"Error: --kanmixer-kwargs is not valid JSON: {exc}", err=True)
            raise typer.Exit(1) from exc
        if not isinstance(parsed_kanmixer_kwargs, dict):
            typer.echo("Error: --kanmixer-kwargs must be a JSON object.", err=True)
            raise typer.Exit(1)
    normalized_naive_method = naive_method
    if model_name == MODEL_NAIVE:
        try:
            normalized_naive_method = normalize_method(naive_method)
        except ValueError as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(1) from exc
        if epochs < 0:
            typer.echo("Error: --epochs must be >= 0.", err=True)
            raise typer.Exit(1)
    if smoke:
        fraction = SMOKE_FRACTION
        epochs = SMOKE_EPOCHS
        stride = SMOKE_STRIDE
        typer.echo(
            f"Smoke: fraction={fraction} epochs={epochs} stride={stride} "
            "(30 min between windows)"
        )
    if model_name == MODEL_SUGAR_JEPA2 and jepa_window % jepa_patch_size != 0:
        typer.echo(
            f"Error: --jepa-window ({jepa_window}) must divide --jepa-patch-size "
            f"({jepa_patch_size}).",
            err=True,
        )
        raise typer.Exit(1)
    if model_name == MODEL_JEPA_FORECASTER:
        from cf_jepa.forecaster import DECODER_KINDS

        if input_steps % jepa_patch_size != 0:
            typer.echo(
                f"Error: --input-steps ({input_steps}) is the JEPA context and must be a "
                f"multiple of --jepa-patch-size ({jepa_patch_size}).",
                err=True,
            )
            raise typer.Exit(1)
        if jepa_decoder not in DECODER_KINDS:
            typer.echo(f"Error: --jepa-decoder must be one of {DECODER_KINDS}.", err=True)
            raise typer.Exit(1)
    # --no-jepa-init exists because passing an empty --jepa-init is not reliably
    # expressible: the wave scripts word-split $EXTRA, so `--jepa-init ''` arrives as the
    # literal two-character string. And the default is the fixture, not empty -- so an arm
    # that merely omits the flag is pretrained while reading as a control.
    init_path = "" if no_jepa_init else jepa_init.strip()
    jepa_families = (MODEL_SUGAR_JEPA2, MODEL_JEPA_FORECASTER)
    if model_name in jepa_families and freeze_jepa and not init_path:
        typer.echo("Error: --freeze-jepa requires --jepa-init.", err=True)
        raise typer.Exit(1)
    if model_name in jepa_families and init_path:
        # A directory is accepted as well as a file, so an arm's recipe can name the
        # pretraining output directory it will consume before that pretrain has produced its
        # timestamped run: `resolve_encoder_checkpoint` follows `latest.txt` and picks
        # `encoder_best.pt`. Until it did, a consuming arm could only be launched by hand
        # with an exported TRUNK, and forgetting silently fell back to the Loop fixture.
        try:
            resolved_init = resolve_encoder_checkpoint(resolve_project_path(Path(init_path)))
        except FileNotFoundError as exc:
            typer.echo(f"Error: JEPA encoder not found: {exc}", err=True)
            raise typer.Exit(1) from exc
        init_path = str(resolved_init)
    predictor_path = jepa_predictor_init.strip() if model_name == MODEL_JEPA_FORECASTER else ""
    if model_name == MODEL_JEPA_FORECASTER:
        # The default --jepa-init is the jepa-288 fixture, which has no predictor on disk.
        # A forecaster that loads an encoder and rolls it forward with a random predictor is
        # a different arm from the one the plan describes, so it has to be asked for by name.
        if init_path and not predictor_path and not jepa_random_predictor:
            typer.echo(
                "Error: --model jepa_forecaster with --jepa-init needs --jepa-predictor-init "
                "<run>/predictor_best.pt from the same pretraining run; pass "
                "--jepa-random-predictor for the random-predictor ablation, or --no-jepa-init "
                "for the no-pretraining control.",
                err=True,
            )
            raise typer.Exit(1)
        if predictor_path and not init_path:
            typer.echo(
                "Error: --jepa-predictor-init without --jepa-init: a predictor pretrained on "
                "one encoder's latents means nothing over a random encoder.",
                err=True,
            )
            raise typer.Exit(1)
        if predictor_path:
            resolved_pred = resolve_project_path(Path(predictor_path))
            if not resolved_pred.is_file():
                typer.echo(f"Error: JEPA predictor not found: {resolved_pred}", err=True)
                raise typer.Exit(1)
            predictor_path = str(resolved_pred)

    if refit and not manifest:
        typer.echo("Error: --refit needs --manifest (it folds the manifest's tune partitions in).", err=True)
        raise typer.Exit(1)
    if init_from:
        resolved_from = resolve_project_path(Path(init_from))
        if not (resolved_from / "best_model.pt").is_file():
            typer.echo(f"Error: --init-from {resolved_from} has no best_model.pt", err=True)
            raise typer.Exit(1)
        if model_name not in INIT_FROM_FAMILIES:
            typer.echo(
                f"Error: --init-from is supported for {', '.join(sorted(INIT_FROM_FAMILIES))}, "
                f"not {model_name}.",
                err=True,
            )
            raise typer.Exit(1)
        init_from = str(resolved_from)
    if resume_from:
        # A run directory is the natural thing to type and the wrong thing to pass, so
        # accept it and name the file inside it rather than failing on a path that is
        # obviously the right run.
        resolved_resume = resolve_project_path(Path(resume_from))
        if resolved_resume.is_dir():
            resolved_resume = resolved_resume / "last_checkpoint.pt"
        if not resolved_resume.is_file():
            typer.echo(
                f"Error: --resume-from {resolved_resume} is not a checkpoint file. A paused "
                "run keeps one at <run dir>/last_checkpoint.pt, written at the end of every "
                "epoch; if that file is absent the run never completed an epoch and there is "
                "nothing to resume.",
                err=True,
            )
            raise typer.Exit(1)
        if model_name not in RESUME_FAMILIES:
            typer.echo(
                f"Error: --resume-from is supported for {', '.join(sorted(RESUME_FAMILIES))}, "
                f"not {model_name}.",
                err=True,
            )
            raise typer.Exit(1)
        resume_from = str(resolved_resume)

    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    try:
        run_dirs = run_competition_train(
            model_name=model_name,
            train_path=train_path,
            out_dir=out_dir,
            device_name=device_name,
            fraction=fraction,
            epochs=epochs,
            window_stride=stride,
            val_window_stride=None if val_stride <= 0 else val_stride,
            seed=seed,
            loss=normalized_loss,
            holdout=holdout,
            val_fraction=val_fraction,
            batch_size=batch_size,
            grad_accum_steps=grad_accum_steps,
            input_steps=input_steps,
            horizon=horizon,
            d_model=d_model,
            n_heads=n_heads,
            n_blocks=n_blocks,
            ff_units=ff_units,
            dropout=dropout,
            lr=lr,
            weight_decay=weight_decay,
            patience=patience,
            precision=precision,
            num_workers=num_workers,
            jepa_window=jepa_window,
            jepa_patch_size=jepa_patch_size,
            jepa_embed_dim=jepa_embed_dim,
            jepa_layers=jepa_layers,
            jepa_heads=jepa_heads,
            jepa_norm=jepa_norm,
            jepa_lr=jepa_lr,
            jepa_init=init_path,
            freeze_jepa=freeze_jepa,
            jepa_predictor_init=predictor_path,
            jepa_pred_lr=jepa_pred_lr,
            jepa_pred_dim=jepa_pred_dim,
            jepa_pred_layers=jepa_pred_layers,
            jepa_pred_heads=jepa_pred_heads,
            jepa_pred_extra_layers=jepa_pred_extra_layers,
            jepa_decoder=jepa_decoder,
            jepa_decoder_hidden=jepa_decoder_hidden,
            jepa_decoder_layers=jepa_decoder_layers,
            jepa_anchor=jepa_anchor,
            nf_arch=nf_arch,
            nf_kwargs=parsed_nf_kwargs,
            sf_method=normalized_sf_method,
            sf_n_jobs=sf_n_jobs,
            sf_kwargs=parsed_sf_kwargs,
            naive_method=normalized_naive_method,
            naive_slope_steps=naive_slope_steps,
            gbm_params=parsed_gbm_kwargs,
            gbm_max_windows=gbm_max_windows,
            tabpfn_adapt=tabpfn_adapt,
            tabpfn_steps=tabpfn_steps,
            tabpfn_context_rows=tabpfn_context_rows,
            tabpfn_context_mode=tabpfn_context_mode,
            tabpfn_context_stride=tabpfn_context_stride,
            tabpfn_max_windows=tabpfn_max_windows,
            tabpfn_model_version=tabpfn_model_version,
            tabpfn_target_space=tabpfn_target_space,
            tabpfn_n_estimators=tabpfn_n_estimators,
            tabpfn_query_chunk=tabpfn_query_chunk,
            tabpfn_eval_windows=tabpfn_eval_windows,
            tabpfn_finetune_step=tabpfn_finetune_step,
            tabpfn_finetune_epochs=tabpfn_finetune_epochs,
            tabpfn_finetune_chunk=tabpfn_finetune_chunk,
            tabpfn_finetune_lr=tabpfn_finetune_lr,
            tabpfn_epoch_timeout_seconds=tabpfn_epoch_timeout_seconds,
            tabpfn_feature_set=tabpfn_feature_set,
            kanmixer_kwargs=parsed_kanmixer_kwargs,
            kanmixer_reg_weight=kanmixer_reg_weight,
            conv_stem=conv_stem,
            min_input_steps=min_input_steps,
            conv_encoder=conv_encoder,
            conv_kernels=conv_kernels,
            citras_base_model=citras_base_model,
            citras_revision=citras_revision,
            citras_covariates=citras_covariates,
            citras_adapt=citras_adapt,
            future_channels=future_channels,
            future_dropout=future_dropout,
            citras_lora_rank=citras_lora_rank,
            t0_base_model=t0_base_model,
            t0_revision=t0_revision,
            t0_covariates=t0_covariates,
            t0_adapt=t0_adapt,
            t0_lora_rank=t0_lora_rank,
            t0_covariate_mode=t0_covariate_mode,
            external_pool=external_pool,
            ilet_pool=ilet_pool,
            full_ilet_pair=(DEFAULT_ILET_PAIR if full_ilet and model in CONTRACT_FAMILIES else None),
            gap_mode=gap_mode,
            post_gap_steps=post_gap_steps,
            gap_covariates=tuple(c.strip() for c in gap_covariates.split(",") if c.strip()),
            ragged_crop=ragged_crop,
            history_patch=history_patch,
            chronos_base_model=chronos_base_model,
            chronos_revision=chronos_revision,
            chronos_covariates=chronos_covariates,
            chronos_adapt=chronos_adapt,
            chronos_lora_rank=chronos_lora_rank,
            toto_size=toto_size,
            toto_revision=toto_revision,
            toto_covariates=toto_covariates,
            monitor=monitor,
            loss_endpoint_min=loss_endpoint_min,
            compile_mode=compile_mode,
            manifest_path=manifest,
            sources=source or None,
            init_from=init_from,
            resume_from=resume_from,
            refit=refit,
            screen_dir=screen_dir,
            citras_metadata=citras_metadata,
        )
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc
    # One line per run directory, because `--nf-arch A,B,C` produces one per
    # architecture. `slurm/common.sh` parses this prefix to find the directory it
    # must submit and record, so the prefix stays exactly as it was for the single
    # run every other family produces.
    for run_dir in run_dirs:
        typer.echo(f"Run directory: {run_dir}")
    typer.echo("Board primaries: 60-min MARD (lower) and DTS-A (higher); RMSE is a tiebreaker.")
    typer.echo("Score a live file with: uv run glucose metabonet score --pred <parquet>")


if __name__ == "__main__":
    typer.run(train)
