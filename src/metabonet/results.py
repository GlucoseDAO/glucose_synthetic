"""The committed leaderboard: one row per scored submission, tracked in git.

Run artifacts live under ``data/output/``, which is gitignored, so until now a
comparative number reached the repository only when somebody retyped it into a
markdown table. Nothing could diff two runs, and nothing caught a doc table that
had gone stale. This module keeps the numbers themselves under version control.

``glucose metabonet record`` scores a submission and appends (or replaces) its
row, so a recorded number is always one the scorer produced, never one that was
typed. ``glucose metabonet leaderboard`` renders the table for a document.
"""
from __future__ import annotations

import csv
import json
import os
import re
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from collections.abc import Mapping
from typing import Any, NamedTuple

from metabonet import data_sources
from common.paths import resolve_project_path
from common.textio import open_text_tolerant, read_text_tolerant

#: An absolute POSIX path appearing inside a free-text notes field.
#:
#: The lookbehind is load-bearing. Without it the pattern also matches the tail
#: of an *already relative* path -- ``data/output/runs/...`` matches from its
#: first slash -- and :func:`portable_path` then reads that tail as absolute,
#: fails to relativise it, and falls back to the basename. The visible damage is
#: a run directory silently rewritten to ``datametabonet_citras_h24_...``: the
#: leading ``data`` glued to the basename, every separator gone, and the link
#: from a leaderboard row to its ``tuning_meta.json`` broken. Only match a slash
#: that starts a path: at the beginning, or after whitespace, ``=``, or a quote.
_NOTES_ABS_PATH = re.compile(r"(?<![\w.~/-])/[^\s,;]+")

LEADERBOARD_PATH: Path = Path("docs/metabonet/results/leaderboard.csv")
MARKDOWN_LEADERBOARD_PATH: Path = Path("docs/metabonet/results/LEADERBOARD.md")
ADDITIONAL_EVAL_PATH: Path = Path("docs/metabonet/results/additional_eval.csv")

#: Column order of the CSV. `label` + `horizon_min` is the primary key.
COLUMNS: tuple[str, ...] = (
    "label",
    "family",
    "mode",
    "horizon_min",
    "MARD",
    "DTS_A",
    "RMSE",
    "MAE",
    "bias",
    # The same two board metrics split by whether the person is in train.parquet:
    # 169 of the live set's 351 people are (*known*), 182 are not (*new*). The
    # pooled MARD above mixes them; the annual competition scores new people only,
    # so ``MARD_new`` is the column that predicts it and ``MARD_known - MARD_new``
    # is how much of a row's pooled score is memory. Written by the scorer
    # (``score_by_population``); blank when train.parquet was not at hand.
    "MARD_known",
    "MARD_new",
    "DTS_A_known",
    "DTS_A_new",
    "n_rows",
    "corpus",
    "run_dir",
    "pred_file",
    "scored_at",
    # When the run itself started, from its own ``tuning_meta.json``. ``scored_at`` is when
    # somebody got round to recording it, which can be days later and is not the question a
    # reader asks of a board: "is this row from before or after we fixed the split" is
    # answered by when the model trained (Anton, 2026-09-15).
    "trained_at",
    # The configuration that produced the row. Read from the run's own
    # ``tuning_meta.json`` rather than typed, for the same reason the metrics
    # are: a hyperparameter nobody can query is a hyperparameter nobody checks.
    # These used to live as prose inside `notes`, phrased differently row to
    # row, so "what learning rate did the CITRAS arms use" meant grepping.
    "loss",
    "lr",
    "epochs",
    "batch_size",
    "input_steps",
    "seed",
    "manifest_hash",
    # Which post-origin channels the model consumes. The board allows what-if
    # models (toolkit README: "models that condition on known future inputs ...
    # are allowed", both formats), so a row that used them and a row that did
    # not are answers to different questions -- exactly like `mode`. A table
    # that does not separate them is not comparable.
    "future_cov",
    # Why no submission may be built from this row, in a sentence, or blank when one may.
    #
    # `future_cov` carries the rule a TOOL can apply: `basal` announced on an AID row is
    # computed from future CGM through the control loop, which is a fact about the channel.
    # Which OTHER channels are loop-closed is a finding rather than a rule, and it is not the
    # same answer for every corpus: W24.C measured the bolus channel as largely automated
    # correction dosing on the 84.36 per cent of rows that are closed-loop, with no row-level
    # flag separating a meal dose from a controller output, while a bolus channel on an
    # open-loop corpus is a plan a person entered. A membership test cannot express that, and
    # one written as if it could would demote honest rows on another corpus.
    #
    # So the judgement is stated by whoever made it and read by the tools, exactly as
    # `gated by:` and `no consumer:` are. Until 2026-09-20 there was nowhere to state it:
    # two ConvTransformer rows demoted on W24.C's finding ranked second and third in
    # `LEADERBOARD.md` with nothing saying so, above the best submittable arm, and the harm
    # named was that somebody submits 14.21 (secretary seat). Blank means undeclared, never
    # "checked and fine".
    "not_a_candidate",
    # How the announced-future stream was FILLED at inference, from `submit --future-mode`:
    # `served` (the board submission), `withheld` (the trained block at its trained width, all
    # NaN) or `perturbed` (the same blocks dealt to the wrong origins). Blank means not
    # recorded, which for every row written before 2026-09-20 means `served`, and is not
    # back-filled as such because nobody checked.
    #
    # It exists because two guards were mutually exclusive without it. `unpaired_what_if` asks
    # every future-covariate row for a withheld twin, and a twin recorded honestly carries
    # `future_cov=none` -- while `attest_board` compares that cell against the run's own
    # metadata, which says `carbs`, because the run was TRAINED on the announcement it was
    # DENIED at inference. Adding the twins took `unpaired_what_if` from 32 to 28 and produced
    # roughly 28 attest findings across eight checkpoints, so the finalist gate could not be run
    # without turning `--check` red (launching seat via the secretary, 2026-09-20). What was
    # missing is that the row recorded what it was trained with and never what it was served.
    "future_mode",
    # How often the model was trained *without* the announced horizon, which is the
    # other half of the what-if declaration rather than a detail of it. A run trained
    # at 0.5 saw the block absent on half its windows and still forecasts for the
    # 68.5 % of origins where nobody declared a meal; a run trained at 0.0 was taught
    # that an announcement is always present, and is a different model carrying the
    # same channel list. Two rows whose `future_cov` both read `carbs` are not
    # comparable without this number, and no generated view could tell them apart
    # until it had a column (found 2026-09-18).
    "future_dropout",
    # Where the weights started. Three answers, and a board that does not separate
    # them cannot tell a learned architecture from a good checkpoint: ``scratch``
    # (random init), ``public:<model id>@<revision>`` (a released checkpoint, not
    # trained on glucose), ``run:<run dir>`` (one of our own scored runs -- the
    # finalist refits warm-start this way), ``jepa:<file>`` (a pretrained JEPA
    # encoder under a SugarJepa2 forecaster).
    "init",
    # The past-only channels the model consumes beside glucose. ``none`` is a
    # glucose-only model. This is what ``cov`` / ``nocov`` in a label means, made
    # queryable; ``future_cov`` above is the *post-origin* question and stays
    # separate because the board treats what-if rows differently.
    "covariates",
    # Exposure and cost, read from the run directory. METHODOLOGY §4 says "record
    # ... GPU-hours" and until 2026-09-15 no column held them, so a 1 GPU-hour
    # CITRAS row and a 40 GPU-hour Ultra row were indistinguishable. Blank means
    # the run directory could not be read, never zero.
    "train_windows",   # windows the trainer could draw from per epoch (the pool)
    "epochs_run",      # epochs actually completed, from the per-epoch metrics file
    "windows_seen",    # exposure: windows the optimizer actually consumed over THIS run
    "windows_seen_total",  # the same summed through the init_from chain of warm starts; blank if any link is unknown
    "gpu_hours",       # wall-clock the run held its device: start_time -> last write
    "git_head",        # the commit the job was SUBMITTED from (launch ledger); blank before 2026-09-19
    "tree_dirty",      # 1 if tracked files were modified at submit, 0 if clean, blank if unknown
    # Whether a run had anything left to gain, which is the question that decides
    # where the next device goes. `epochs_run` alone cannot answer it: 12 of 12 and
    # 12 of 30 are the same cell and opposite decisions, and until 2026-09-19 the
    # only place the difference was written down was the training curve on the
    # cluster, which a laptop cannot read. Together with `epochs` (the budget the
    # run was given) these five say whether more epochs are worth buying, and what
    # buying them would cost. All five are read from the run's own per-epoch file;
    # blank means that file could not be read, never zero.
    "best_epoch",      # the epoch whose validation MARD was best -- the checkpoint that scored
    "stopped_because", # `budget`, `early_stop` or `incomplete`; see `_stopped_because`
    # The same question answered by the trainer instead of by us, read from the run's own
    # `best_info.json`. `best_epoch` above is the epoch whose validation MARD was best;
    # these two are the epoch the trainer's own monitor kept a checkpoint for, and the name
    # of the metric it watched. They legitimately differ -- W24.13 reads 11 above and 12
    # here, because that run selects on `val_loss` while the two epochs tie in the MARD
    # column -- and a reader who sees only one of them is trusting whichever file they
    # happened to open. Blank in `trainer_best_epoch` means `best_info.json` was unreadable
    # or absent. Blank in `trainer_monitor` means the file did not NAME a monitor: Ultra
    # records the metrics it chose on but not which one decided, the JEPA pretrainer writes
    # a prose `criterion` instead, and CITRAS runs from before the key existed have only an
    # epoch. It is never inferred from the family, because the column is what the trainer
    # wrote down, not what reading its source suggests it must have meant.
    "trainer_best_epoch",
    "trainer_monitor",
    "last_gain",       # validation MARD gained by the last recorded epoch; positive is better
    "epoch_minutes",   # median wall-clock minutes per completed epoch -- the price of one more
    "train_hours",     # summed per-epoch wall clock: time inside epochs, not the whole job
    # Which manifest partitions were trained on. ``fit`` is the screen; a refit says
    # ``fit,tune_known`` (validated on ``tune_new``) and is rendered in its own table,
    # because a model that saw part of the screen's validation data is not
    # comparable to one that was selected on it.
    "train_partitions",
    # The training parquet the run read, repo-relative in the tree (``train_parquet`` in its
    # run metadata, written by every trainer since 2026-09-25). Blank on older rows, which
    # never recorded it. A value other than env.sh's default renders as a warning in the
    # Training data column (``metabonet.data_sources``); W31.1 trained on MetaboNet plus iLet
    # with nothing on the board able to say so.
    "train_parquet",
    # The rows a blend or seed average was built from, as current leaderboard labels
    # separated by ``;`` in the order they were averaged. A composite has no run
    # directory of its own -- its provenance *is* this list -- and until 2026-09-15 the
    # list lived only as prose in ``notes``, so the eleven best-documented rows on the
    # board rendered twenty *not recorded* cells each. Blank for a single run.
    "components",
    "notes",
)

#: The known / new population split of the two board metrics (see COLUMNS).
POPULATION_COLUMNS: tuple[str, ...] = ("MARD_known", "MARD_new", "DTS_A_known", "DTS_A_new")


def population_cell(row: dict[str, str], metric: str) -> str:
    """``known / new`` for one metric, e.g. ``16.05 / 16.20``; words when blank."""
    known = str(row.get(f"{metric}_known", "")).strip()
    new = str(row.get(f"{metric}_new", "")).strip()
    if not known and not new:
        return NOT_RECORDED
    fmt = lambda v: f"{float(v):.2f}" if v else "—"  # noqa: E731
    return f"{fmt(known)} / {fmt(new)}"


def rescore_populations(
    rows: list[dict[str, Any]], *, train_path: Path, targets_path: Path
) -> int:
    """Fill blank known/new cells for every row whose prediction file is readable.

    Returns the number of rows filled. The prediction parquet is the recorded
    artifact, so this is a re-read of the scorer's own input, not a retyped
    number; a row whose file is not on this machine stays blank.
    """
    from metabonet.score import score_by_population

    filled = 0
    for row in rows:
        if all(str(row.get(c, "")).strip() for c in POPULATION_COLUMNS):
            continue
        pred = str(row.get("pred_file", "")).strip()
        if not pred:
            continue
        pred_path = resolve_project_path(Path(pred))
        if not pred_path.is_file():
            continue
        try:
            horizon = int(row.get("horizon_min", 60))
            scores = score_by_population(pred_path, targets_path, train_path, horizon=horizon)
        except (ValueError, OSError):
            continue
        for key in POPULATION_COLUMNS:
            if scores.get(key) not in (None, ""):
                row[key] = f"{float(scores[key]):.4f}"
        filled += 1
    return filled


#: ``train_partitions`` of a screened row, and of a refit row (which validates on
#: ``tune_new`` -- a refit never runs without a held-out set).
PARTITIONS_SCREEN: str = "fit"
PARTITIONS_REFIT: str = "fit,tune_known"


def normalize_partitions(value: Any) -> str:
    """``train_partitions`` in the one spelling every reader compares: ``fit,tune_known``.

    `metabonet.train` writes a comma-joined string, while the CF-JEPA trainers write a JSON
    list, which reaches the CSV as ``['fit']``. Compared as strings against ``fit``, that
    list read as a refit, so the 72 CovariateJepaForecaster rows, trained on ``fit`` alone,
    were rendered in the refit tables of LEADERBOARD.md, under a heading that says they saw
    ``tune_known`` too (found 2026-09-25). A list, a tuple, the string of either, or a
    comma list all come back as the same comma-joined roles, in the order given.
    """
    if isinstance(value, (list, tuple)):
        parts = [str(v) for v in value]
    else:
        text = str(value or "").strip()
        if text.startswith("[") or text.startswith("("):
            text = text[1:-1]
        parts = text.split(",")
    cleaned = [p.strip().strip("'\"").strip() for p in parts]
    return ",".join(p for p in cleaned if p)

#: Post-origin channels a row may declare in ``future_cov``.
#:
#: ``basal`` is deliberately listed and deliberately dangerous: 85.7 % of rows
#: are AID (automated insulin delivery), where future basal is computed by a
#: closed-loop algorithm *from future CGM*. Conditioning on it is reading a
#: function of the target through the control loop, not conditioning on a plan.
#: Admissible as a labelled upper bound, never as a finalist.
FUTURE_CHANNELS: tuple[str, ...] = ("carbs", "bolus", "basal")

#: A row that consumes nothing after its origin. Every row recorded before the
#: column existed is this: `submit` builds `features[start : j + 1]`, which ends
#: at the origin, so the whole board to date is past-only by construction.
FUTURE_NONE: str = "none"


def normalise_future_cov(value: str) -> str:
    """Canonical, sorted channel list. Raises on an unknown channel."""
    text = (value or "").strip().lower()
    if not text or text == FUTURE_NONE:
        return FUTURE_NONE
    parts = sorted({p.strip() for p in text.split(",") if p.strip()})
    unknown = [p for p in parts if p not in FUTURE_CHANNELS]
    if unknown:
        raise ValueError(
            f"unknown future covariate channel(s): {', '.join(unknown)}; "
            f"expected any of {', '.join(FUTURE_CHANNELS)} or {FUTURE_NONE!r}"
        )
    return ",".join(parts) if parts else FUTURE_NONE

#: What this corpus has established about a post-origin channel, one sentence per channel.
#:
#: A corpus-level fact, inherited by ANY arm that announces the channel, and kept apart from
#: whatever a particular arm measured. The secretary seat found the two mixed in one shared
#: paragraph on W27.4 and W27.6: half of it is W24.C's bolus-event counts, the 84.36 per cent
#: closed-loop share and the absence of a row-level flag separating a meal dose from automated
#: dosing -- true of every arm on this data -- and half is W27.7's decomposition on
#: ConvTransformer at 24 h, which is a measurement on one family. Reusing the whole paragraph on
#: a CITRAS row would assert the family-specific half where nobody measured it.
CORPUS_DEMOTIONS: dict[str, str] = {
    "bolus": ("W24.C measured the bolus channel on this corpus as largely automated correction "
              "dosing: 84.36 per cent of rows are closed-loop and no row-level flag separates a "
              "meal dose a person entered from a controller output, so an announced bolus is "
              "partly a function of future CGM"),
}


def demotion_reason(channel: str = "", arm_measured: str = "") -> str:
    """The sentence a demoted row carries: the corpus clause, then what this arm measured.

    Either half may be absent. A channel with no entry in :data:`CORPUS_DEMOTIONS` contributes
    nothing rather than a guess, because a demotion whose reason nobody wrote is one nobody can
    check or reverse.
    """
    parts: list[str] = []
    for name in (channel or "").split(","):
        clause = CORPUS_DEMOTIONS.get(name.strip().lower())
        if clause and clause not in parts:
            parts.append(clause)
    if arm_measured.strip():
        parts.append(arm_measured.strip())
    return "; ".join(parts)


def is_upper_bound(row: Mapping[str, Any]) -> bool:
    """Does this row exist as a diagnostic that can never be submitted?

    ``basal`` in ``future_cov`` is the rule stated at :data:`FUTURE_CHANNELS`: on an AID row
    future basal is computed by a closed-loop algorithm *from future CGM*, so conditioning on
    it reads a function of the target back through the control loop. Admissible as a labelled
    upper bound, never as a finalist.

    It takes any mapping carrying a ``future_cov`` key, because two different readers ask it
    of two different artifacts and must not disagree: ``scripts/dashboard.py`` asks it of a
    leaderboard row, and ``metabonet.analysis.scaling`` asks it of a run's own
    ``tuning_meta.json``. The board's cell is written from that same metadata through
    :func:`normalise_future_cov`, which lowercases and sorts the channels and changes nothing
    about the membership test, so the two artifacts give the same answer by construction.

    **Not a candidate is not implausible, and no threshold expresses it.** Such a row is real
    and its number is honest: on 2026-09-19 one headed the board at 9.84 against a 15.53
    leader, and the sensor-floor tripwire could not see it because 9.84 is above 9. The same
    row then topped SCALING.md's headroom table at 10.45, six points clear, where METHODOLOGY
    4.1 spends a scale-up slot by rank -- so the documented procedure pointed a device at the
    one run it is forbidden to promote.

    Two questions, and only one of them is a rule. ``basal`` in ``future_cov`` is the rule, and
    it holds wherever the corpus is closed-loop. Whether some OTHER announced channel is
    loop-closed is a *finding* about a corpus -- W24.C measured our bolus channel as largely
    automated correction dosing, while a bolus channel on an open-loop corpus is a plan a person
    entered -- so it is declared in ``not_a_candidate``, by whoever established it, and read
    here. A membership test written as though the finding were a rule would silently demote
    honest rows elsewhere. The declaration carries its reason because a bare flag would make the
    next reader re-derive the finding or trust it blind.

    A mapping with no ``future_cov`` key and no declaration answers ``False``, which is
    *unknown* read as eligible rather than a claim that the row is a candidate. It is the deliberate choice
    between two wrong answers: refusing to rank every run whose metadata predates the column
    would empty both tables.
    """
    if str(row.get("not_a_candidate") or "").strip():
        return True
    channels = {
        c.strip().lower()
        for c in str(row.get("future_cov") or "").split(",")
        if c.strip()
    }
    return "basal" in channels


def future_cov_text(channels: str, dropout: Any = "") -> str:
    """The announced-future declaration as a reader needs it: the channels, and how
    often the model was trained without them.

    Both halves are comparability facts and only one of them used to be rendered. The
    dropout fraction is the share of training windows whose announced horizon was
    hidden, so a run at 0.5 learned both regimes -- announced and not -- and degrades to
    the past-only case on an origin where nobody declared a meal, while a run at 0.0 was
    trained to expect an announcement every time. Those are different models, they carry
    the same ``future_cov`` cell, and a table that prints only the channel list invites
    the reader to compare them.

    ``0`` is spelled out rather than printed as a percentage, because "never withheld
    during training" is the case that needs to be read and ``0 %`` is easy to skim past.
    """
    text = (channels or "").strip()
    if not text:
        return NOT_RECORDED
    if text == FUTURE_NONE:
        return FUTURE_NONE
    raw = str(dropout if dropout is not None else "").strip()
    if not raw:
        # The channels are known and the dropout is not: say so, rather than letting a
        # silent omission read as "none was applied".
        return f"{text}, training dropout {NOT_RECORDED}"
    try:
        fraction = float(raw)
    except ValueError:
        return f"{text}, training dropout {raw}"
    if fraction <= 0.0:
        return f"{text}, never withheld during training"
    return f"{text}, withheld on {fraction * 100:g} % of training windows"


#: ``tuning_meta.json`` key -> leaderboard column, for the config columns above.
_CONFIG_KEYS: dict[str, str] = {
    "loss": "loss",
    "lr": "lr",
    "epochs": "epochs",
    "batch_size": "batch_size",
    "input_steps": "input_steps",
    "seed": "seed",
    "manifest_hash": "manifest_hash",
    "future_covariates": "future_cov",
    "future_cov": "future_cov",   # the CITRAS path writes this key; the other name never matched it
    "future_dropout": "future_dropout",
    "init": "init",
    "covariates": "covariates",
    "train_partitions": "train_partitions",
    "train_parquet": "train_parquet",
    "start_time": "trained_at",
}

#: The three past-only channels every SugarOne-shaped window carries beside glucose.
PAST_CHANNELS: str = "basal,bolus,carbs"

#: Families whose windows are ``(B, T, 4)`` and whose model reads all four channels
#: by construction, so the covariate answer follows from ``model_type`` alone. Ultra's
#: backbone is SugarOne's three-stream cross-attention over the same window, and the
#: GBM's tabular features are built from every channel (``gbm_baselines.features``
#: refuses a window that does not have all four). ``sugar_glucofm`` is
#: ``SugarGlucoFMModel`` -- "SugarOne backbone, three covariate streams, and GlucoFM as the
#: fourth" -- which is also what the opencgm state-event arms train (their trunk replaces
#: only the fourth stream; ``opencgm_stateevent/metabonet/trunk.py`` says so).
_FOUR_CHANNEL_FAMILIES: frozenset[str] = frozenset(
    {"sugar_one", "kanmixer", "conv_transformer", "sugar_jepa2", "sugar_ultra", "sugar_glucofm", "gbm", "tabpfn"}
)

#: Families that never hold a GPU: the boosted trees train on CPU cores, so their
#: ``gpu_hours`` cell is *not applicable* rather than a lost record.
CPU_ONLY_FAMILIES: frozenset[str] = frozenset({"gbm"})

#: Families with no learned weights at all: persistence and trend rules, and the
#: statsforecast fits, which refit a formula per window. Nothing about them trained, so
#: their training columns are *not applicable* rather than *not recorded*.
RULE_BASED_FAMILIES: frozenset[str] = frozenset({"naive", "sf"})

#: Families that fit, but not in epochs: gradient-boosted trees have rounds and rows, not
#: epochs and windows seen, and an in-context TabPFN never fits at all -- its "training"
#: installs a block of labelled rows -- so those two columns are *not applicable* to both.
#: A TabPFN run under ``--tabpfn-adapt finetune`` does have epochs, but they are upstream's
#: and are recorded as ``tabpfn_finetune_epochs`` rather than in the shared column.
EPOCHLESS_FAMILIES: frozenset[str] = frozenset({"gbm", "tabpfn"})

#: Families fitted from released weights: ``<family>_base_model`` and ``<family>_revision``
#: in the run metadata name the checkpoint, ``<family>_covariates`` says whether the
#: past channels were fed.
_PUBLIC_CHECKPOINT_FAMILIES: tuple[str, ...] = ("citras", "t0", "chronos")

#: Per-epoch metrics files, one row per completed epoch. The shared loop and Ultra
#: write ``epoch_metrics.csv``; SugarJepa2's loop writes ``training_metrics.csv``.
_EPOCH_FILES: tuple[str, ...] = ("epoch_metrics.csv", "training_metrics.csv")

#: Files a training loop writes as it goes; the newest of them is when the run
#: last touched its device, which is the end of the wall-clock we charge it.
_LAST_WRITE_FILES: tuple[str, ...] = (
    "best_model.pt", "last_model.pt", "last_checkpoint.pt", "best_info.json",
    "epoch_metrics.csv", "training_metrics.csv", "run.json", "DONE", "FAILED",
)


#: The `init` values that name a path rather than a public checkpoint. `public:<id>@<rev>` is a
#: model id and must not be touched; these two carry a run directory or a checkpoint file.
_INIT_PATH_PREFIXES: tuple[str, ...] = ("run:", "jepa:")

#: The word this repository already uses for a path it cannot express relative to the project:
#: `slurm/common.sh` (line 204) and `scripts/dashboard.py` (line 2728) both emit it. It is here
#: so an `init` cell that cannot be made portable says so in the same vocabulary as the rest.
OUTSIDE_REPO: str = "outside-repo:"


#: The repository root, spelled the way the files beneath it are, following no link: a run
#: reached through a git-ignored link under `data/output` is inside the project by that path,
#: which is `portable_path`'s rule too.
REPO_ROOT: Path = Path(os.path.abspath(__file__)).parents[2]


def portable_meta(value: Any, root: Path | None = None) -> Any:
    """A run's configuration or metadata with every in-tree absolute path made repo-relative.

    Checkpoints and their JSON sidecars stored `csv`, `out_dir`, `manifest_path` and the
    `*_init` paths as the trainer was handed them, which on the server is absolute, so a
    checkpoint uploaded anywhere carried a login and one machine's layout (secretary seat,
    W24.13, 2026-09-19). The operator decided they are made portable when they are written
    (docs/DECISIONS.md D7).

    One rule for every key, rather than a list of keys that would drift: an absolute path
    inside the repository becomes repo-relative, and anything else is returned unchanged. A
    path outside the tree keeps its absolute spelling on purpose, because some of these fields
    are read back to open a file (`csv` refits scalers), and `portable_provenance`'s
    `outside-repo:` marker would make that impossible. Readers resolve a relative value
    against the repository root (`common.paths.resolve_project_path`), and a checkpoint
    written before this still loads, since nothing in it was rewritten.

    Returns a new structure; the caller's object is not changed, so a trainer that goes on
    using its own config after writing it sees the paths it was given.
    """
    base = Path(os.path.abspath(str(root or REPO_ROOT)))
    if isinstance(value, Mapping):
        return {k: portable_meta(v, base) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(portable_meta(v, base) for v in value)
    text = str(value) if isinstance(value, Path) else value
    if isinstance(text, str) and os.path.isabs(text):
        try:
            return Path(os.path.abspath(text)).relative_to(base).as_posix()
        except ValueError:
            return value
    return value


def portable_provenance(value: str, root: Path | None = None) -> str:
    """A path stored as provenance: repo-relative, or explicitly marked as outside the tree.

    This is what a trainer writes into its own ``tuning_meta.json`` and what `portable_init`
    writes onto the board, and it exists because neither of `portable_path`'s two behaviours is
    right for a provenance cell. Raising refuses to record a real result over the spelling of
    one field. Falling back to the basename is worse than either: `run:cf_jepa_cov_w864` is
    shaped exactly like a repo-relative run directory, names nothing, and reads as provenance
    to every later reader -- the F.4 defect of 2026-09-18, and the reading
    `tests/test_sugar_ultra_trainer.py` caught on 2026-09-20 when a warm start from outside the
    tree recorded the run's bare directory name -- a stamp, an architecture hash and a seed,
    which is exactly the shape of every real run under `data/output/runs/` and resolves to
    nothing.

    So an unexpressible path says so, in the word `slurm/common.sh` and `scripts/dashboard.py`
    already use for it. The value stays useless as a path on purpose: it is a fact about where
    the run lives, and a reader who meets it should symlink the run under
    ``data/output/runs/external/`` and re-record rather than try to follow it.
    """
    text = (value or "").strip()
    if not text:
        return text
    try:
        return portable_path(text, root)
    except ValueError:
        return f"{OUTSIDE_REPO}{Path(text).name}"


def portable_init(value: str) -> str:
    """An ``init`` cell with the machine stripped off the path it names.

    `derive_init` returned whatever the run's metadata recorded, verbatim. Where that was an
    absolute path it went straight into `leaderboard.csv` and `LEADERBOARD.md`, both tracked, so
    a login and one machine's directory layout reached shared history -- and the pre-commit leak
    gate refused every commit in the checkout until it was removed, which stopped the view chain
    publishing for as long as it stood (secretary seat, 2026-09-20).

    It was not a formal match on a pattern: `git show HEAD:…/leaderboard.csv | grep -c
    '/data/<login>/'` was 0 and the working tree was 4, so this was the first absolute path the
    file had ever carried. Every other row's cell reads `run:data/output/runs/...`. The gate did
    exactly its job and waiving it would have committed the path.

    The reason it is a class rather than one row is the secretary's reading and it holds: the
    value is passed through untouched, so whether it is relative has depended entirely on what
    the trainer happened to write. A CF-JEPA encoder run under `data/output/runs/encoders/`
    recorded an absolute one and four rows carried it.

    `public:<id>@<revision>` is left alone -- it is a model id on a hub, not a path on a disk.
    A path that is genuinely outside the project becomes `run:outside-repo:<name>`, which is
    false as a path and therefore cannot be read as one.
    """
    text = (value or "").strip()
    for prefix in _INIT_PATH_PREFIXES:
        if text.lower().startswith(prefix):
            tail = text[len(prefix):].strip()
            if not tail:
                return text
            # `portable_provenance` owns both halves: repo-relative where it can be, and the
            # explicit marker where it cannot. It is shared with the six trainers that write
            # this same value into their own run metadata, so the board and the run directory
            # cannot disagree about how an out-of-tree path is spelled.
            return f"{prefix}{portable_provenance(tail)}"
    return text


def derive_init(meta: dict[str, Any]) -> str:
    """Where a run's weights started, from what its metadata records.

    An explicit ``init`` key wins (runs from 2026-09-15 write one). Older runs are
    read, not guessed: a recorded ``<family>_revision`` is a public checkpoint; a
    recorded ``jepa_init`` path is a pretrained encoder; a ``model_type`` in a
    family that has no pretrained weights at all is ``scratch`` by construction.
    Anything else stays blank -- "not recorded" rather than a plausible word.
    """
    explicit = str(meta.get("init") or "").strip()
    if explicit:
        return portable_init(explicit)
    init_from = str(meta.get("init_from") or "").strip()
    if init_from:
        return portable_init(f"run:{init_from}")
    for family in _PUBLIC_CHECKPOINT_FAMILIES:
        revision = str(meta.get(f"{family}_revision") or "").strip()
        if revision:
            base = str(meta.get(f"{family}_base_model") or family).strip()
            return f"public:{base}@{revision[:8]}"
    model_type = str(meta.get("model_type") or "").strip().lower()
    if model_type in {"sugar_jepa2", "sugar_ultra", "jepa_forecaster"}:
        # Both carry an optional pretrained JEPA encoder; Ultra records it under
        # ``recipe.train.jepa_init`` (promoted by :func:`with_recipe_promoted`).
        jepa_init = str(meta.get("jepa_init") or "").strip()
        return f"jepa:{Path(jepa_init).name}" if jepa_init else "scratch"
    # The opencgm state-event trainer records where its trunk came from: ``random``,
    # or the file of a trunk pretrained on other cohorts.
    trunk_init = str(meta.get("trunk_init") or "").strip()
    if trunk_init:
        return "scratch" if trunk_init.lower() == "random" else f"trunk:{Path(trunk_init).name}"
    # TabPFN never starts from scratch: even the in-context arm carries upstream's
    # released backbone, and which checkpoint version it was is the whole of that
    # row's provenance -- v2 is fitted to synthetic data drawn from structural causal
    # priors, where the v3 prior is undocumented.
    if model_type == "tabpfn":
        version = str(meta.get("tabpfn_model_version") or "").strip()
        return f"public:tabpfn@{version}" if version else "public:tabpfn"
    if model_type in {"sugar_one", "nf", "kanmixer", "conv_transformer", "naive", "sf", "gbm"}:
        return "scratch"
    return ""


def derive_covariates(meta: dict[str, Any]) -> str:
    """The past-only channels a run consumed, from what its metadata records.

    Explicit ``covariates`` wins. For the released-weights families the boolean
    ``<family>_covariates`` decides. The SugarOne-shaped families read every
    channel of their ``(B, T, 4)`` window and cannot be run glucose-only, so
    ``model_type`` alone answers. NeuralForecast is left blank unless recorded:
    whether an architecture reads ``hist_exog`` is a class attribute the old
    metadata did not keep, and a wrong ``none`` there would be a lie.
    """
    explicit = str(meta.get("covariates") or "").strip()
    if explicit:
        return explicit
    for family in _PUBLIC_CHECKPOINT_FAMILIES:
        flag = meta.get(f"{family}_covariates")
        if flag is not None:
            return PAST_CHANNELS if bool(flag) else FUTURE_NONE
    model_type = str(meta.get("model_type") or "").strip().lower()
    if model_type in _FOUR_CHANNEL_FAMILIES:
        return PAST_CHANNELS
    if model_type in RULE_BASED_FAMILIES:
        # ``naive_baselines.naive_model``: "no covariates. The forecast is the last
        # glucose value" -- glucose-only by construction, whatever the window carries.
        return FUTURE_NONE
    return ""


def with_recipe_promoted(meta: dict[str, Any]) -> dict[str, Any]:
    """Ultra's ``config.json`` nests its settings under ``recipe``; lift the ones we read.

    ``loss`` is ``recipe.loss.kind``, ``lr`` and ``jepa_init`` live in ``recipe.train``,
    and the epoch budget is ``budget_windows / windows_per_epoch`` capped by
    ``max_epochs`` (W16.5's config says 30 M / 2 M under a cap of 30, which is the
    "15 budgeted epochs" its row's note describes). A top-level key always wins;
    nothing here overwrites what the trainer wrote flat.
    """
    recipe = meta.get("recipe")
    if not isinstance(recipe, dict):
        return meta
    lifted = dict(meta)
    loss = recipe.get("loss") if isinstance(recipe.get("loss"), dict) else {}
    train = recipe.get("train") if isinstance(recipe.get("train"), dict) else {}
    if "loss" not in lifted and loss.get("kind"):
        lifted["loss"] = loss["kind"]
    if "lr" not in lifted and train.get("lr") not in (None, ""):
        lifted["lr"] = train["lr"]
    if "jepa_init" not in lifted and train.get("jepa_init"):
        lifted["jepa_init"] = train["jepa_init"]
    if "windows_per_epoch" not in lifted and train.get("windows_per_epoch"):
        lifted["windows_per_epoch"] = train["windows_per_epoch"]
    if "epochs" not in lifted:
        try:
            per_epoch = int(train.get("windows_per_epoch") or 0)
            budget = int(train.get("budget_windows") or 0)
            cap = int(train.get("max_epochs") or 0)
        except (TypeError, ValueError):
            per_epoch = budget = cap = 0
        if per_epoch and budget:
            budgeted = budget // per_epoch
            lifted["epochs"] = min(budgeted, cap) if cap else budgeted
        elif cap:
            lifted["epochs"] = cap
    return lifted


#: NeuralForecast keeps whether an architecture read ``hist_exog`` as a class attribute,
#: so ``tuning_meta.json`` cannot say; the trainer prints it once in the training log:
#: ``NeuralForecast: NHITS | hist_exog=['basal', 'bolus', 'carbs'] | params=3,108,266``.
_HIST_EXOG_LINE = re.compile(r"hist_exog=(\[[^\]]*\]|\([^)]*\))")


def covariates_from_training_log(base: Path) -> str:
    """The channels a NeuralForecast run read, from the log that names its directory.

    The log sits beside the run directories, named after the label the run trained
    under, and prints ``Run directory: <path>``; the directory name is the join. Blank
    when no log names the run or the log has no such line.
    """
    parent = base.parent
    if not parent.is_dir():
        return ""
    for log in sorted(parent.glob("*.train.log")):
        try:
            text = log.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if base.name not in text:
            continue
        m = _HIST_EXOG_LINE.search(text)
        if not m:
            return ""
        names = re.findall(r"'([^']+)'", m.group(1))
        return ",".join(names) if names else FUTURE_NONE
    return ""


def epoch_records(base: Path, meta: dict[str, Any] | None = None) -> list[dict[str, str]]:
    """One record per epoch the run closed, oldest first; empty when it closed none.

    One reader for every loop in the repository, so a caller never has to know which
    trainer produced a run in order to ask how it went. The opencgm state-event trainer
    keeps no per-epoch file and instead appends one record per finished epoch to
    ``history`` in ``tuning_meta.json``; those records are stringified here so that a
    caller reads the same shape from either source. A run killed mid-epoch has as many
    records as epochs it finished, which is the count we want.
    """
    for name in _EPOCH_FILES:
        candidate = base / name
        if not candidate.is_file():
            continue
        try:
            with candidate.open(newline="", encoding="utf-8") as handle:
                return list(csv.DictReader(handle))
        except OSError:
            return []
    history = (meta or {}).get("history")
    if isinstance(history, list) and history:
        return [
            {k: ("" if v is None else str(v)) for k, v in record.items()}
            for record in history
            if isinstance(record, dict)
        ]
    return []


def _count_epochs(base: Path, meta: dict[str, Any] | None = None) -> str:
    """Epochs the run completed, as a string; blank when the run directory cannot say."""
    records = epoch_records(base, meta)
    return str(len(records)) if records else ""


#: The validation MARD a training loop writes per epoch, under whichever of these names
#: its trainer chose. Kept in the same order and spelling as the MARD entry of
#: ``dashboard.py``'s ``LIVE_METRICS``, because the two must agree on which number a
#: curve is: the dashboard reports it for a job still training and this module records
#: the same number once the job has finished.
_VAL_MARD_COLUMNS: tuple[str, ...] = ("val_mard_60min", "val_mard_60", "val_mard")

#: The seconds one epoch took, under whichever name the trainer wrote it.
_EPOCH_SECONDS_COLUMNS: tuple[str, ...] = ("epoch_seconds", "seconds", "duration_s", "dt")


def _numeric_series(records: list[dict[str, str]], names: tuple[str, ...]) -> list[tuple[int, float]]:
    """``(epoch, value)`` for one metric, skipping the epochs that did not record it.

    Validation can be skipped for an epoch -- the shared loop writes a blank cell rather
    than a zero when it is -- so the latest *recorded* value is not always the latest
    record. A NaN is dropped for the same reason a blank is: it was written, but it is
    not a measurement.
    """
    out: list[tuple[int, float]] = []
    for position, record in enumerate(records, 1):
        for name in names:
            cell = str(record.get(name) or "").strip()
            if not cell:
                continue
            try:
                value = float(cell)
            except ValueError:
                break
            if value != value:  # NaN
                break
            try:
                epoch = int(float(str(record.get("epoch") or "").strip() or position))
            except ValueError:
                epoch = position
            out.append((epoch, value))
            break
    return out


def argbest_epoch(pairs: list[tuple[int, float]]) -> int:
    """The epoch with the lowest value, and on an exact tie the EARLIEST of them.

    The one place the rule lives, because three readers of the same curve used to apply it
    separately: this module records ``best_epoch`` on a board row,
    ``metabonet.analysis.curves`` marks it on a training curve, and
    ``metabonet.analysis.scaling`` compares it against the last epoch to decide whether a run
    still had headroom -- a verdict that turns on exactly this comparison. Three copies of
    `min` over the same numbers agree until the numbers tie, and then they stop agreeing
    without anything looking wrong.

    Earliest on a tie because that is the only one guaranteed to have been saved: every
    trainer here saves on a strict improvement (``metrics["loss"] < best_val``,
    ``val["mard_60"] < best_mard``, ``hold_loss < best_hold``), so an equal value never
    overwrites. It does not follow that the later epoch was not saved -- a column rounded to
    two decimals hides whether its unrounded value improved, and a trainer watching a
    different monitor may have kept it for a reason this curve cannot see. Where the two
    disagree, that is a fact about the run and is left visible rather than resolved here.
    """
    if not pairs:
        raise ValueError("no epochs to choose between")
    best = min(value for _, value in pairs)
    return min(epoch for epoch, value in pairs if value == best)


def _best_mard_epoch(records: list[dict[str, str]], mard: list[tuple[int, float]]) -> int:
    """The epoch with the best recorded validation MARD, ties resolved by :func:`argbest_epoch`.

    Reported by the secretary seat on 2026-09-19 as a suspected off-by-one: the board row for
    ``metabonet_citras_h24_20260919_010040`` reads 11 while the trainer's ``best_info.json``
    and ``last_checkpoint.pt`` both say 12. It is not one, and neither number is wrong. This
    column is the epoch whose recorded validation MARD was best; that run's trainer selects on
    ``val_loss``, where epoch 12 is better by 3.5e-6 while the two epochs tie at 10.45 in the
    MARD column written here. Two monitors, two answers, both honest.

    The first fix for it broke the tie with ``val_mard``, on the belief that it is the same
    number at more decimals. **It is not**: ``val_mard_60min`` is the 60-minute slice and
    ``val_mard`` is the average over every horizon the run validated -- 11.31 against 10.53 on
    the first epoch of that very run. Breaking a tie in one with the other silently changes
    which question decides the column, and it moved the best epoch of 22 of the 83 runs on the
    board, flipping the ``best_epoch == epochs_run`` headroom verdict on 11 of them. Caught by
    hand-checking one of those runs before the number reached anybody
    (``metabonet_nf_nhits_h24_20260914_084106``: epochs 7 and 12 tie at 17.70 at 60 minutes,
    and the all-horizon column prefers 12 while the 60-minute question cannot tell them apart).

    So the tie is resolved by position alone, and ``_VAL_MARD_COLUMNS`` stays what it always
    was: a list of NAMES the same quantity goes by in different trainers' files, tried in
    order, never mixed within one run.
    """
    return argbest_epoch(mard)


def _stopped_because(
    base: Path, records: list[dict[str, str]], meta: dict[str, Any], best_epoch: int | None
) -> str:
    """Why the run has no thirteenth epoch: ``budget``, ``early_stop`` or ``incomplete``.

    The distinction is the whole reason these columns exist. ``budget`` means the run
    spent every epoch it was given and the curve was cut off by our allowance, so more
    epochs are ours to buy. ``early_stop`` means the loop itself decided there was
    nothing left, having watched the validation metric fail to improve past the best
    epoch, so buying more epochs buys nothing. ``incomplete`` means it stopped short of
    the budget while the best epoch was still the last one -- killed, pre-empted or
    crashed -- and the curve says nothing about headroom either way.

    Read structurally, from the shape of the curve against the budget, rather than from
    the ``patience`` setting: ``patience`` means opposite things in our two trainers (0
    disables early stopping in the shared loop and is the most aggressive setting there
    is in ``citras.finetune``), so a rule written on it would be wrong for one family
    while looking right for the other.

    A ``FAILED`` marker in the run directory settles it before any of that: the job
    script writes it when the trainer raised, and a run that died is ``incomplete``
    however its last epoch happened to sit against the budget.
    """
    if not records:
        return ""
    if (base / "FAILED").exists():
        return "incomplete"
    run = len(records)
    budget_text = str(meta.get("epochs") or meta.get("max_epochs") or "").strip()
    try:
        budget = int(float(budget_text))
    except ValueError:
        return ""
    if budget <= 0:
        return ""
    if run >= budget:
        return "budget"
    if best_epoch is not None and best_epoch < run:
        return "early_stop"
    return "incomplete"


def _gpu_hours(base: Path, meta: dict[str, Any]) -> str:
    """Wall-clock the run held its device, to two decimals, or blank.

    Ultra writes ``wall_hours`` into ``run.json`` at the end and that is taken as
    is. Every other loop writes ``start_time`` into its metadata and nothing at the
    end, so the end is the newest write among the files the loop produces. A run
    still going, or killed, is charged up to its last write -- which is the time
    it actually cost.
    """
    run_json = base / "run.json"
    if run_json.is_file():
        try:
            payload = json.loads(run_json.read_text(encoding="utf-8"))
            hours = payload.get("wall_hours") if isinstance(payload, dict) else None
            if hours not in (None, ""):
                return f"{float(hours):.2f}"
        except (OSError, ValueError, TypeError):
            pass
    start_text = str(meta.get("start_time") or "").strip()
    if not start_text:
        return ""
    try:
        start = datetime.fromisoformat(start_text)
    except ValueError:
        return ""
    last: float | None = None
    for name in _LAST_WRITE_FILES:
        candidate = base / name
        if candidate.is_file():
            mtime = candidate.stat().st_mtime
            last = mtime if last is None else max(last, mtime)
    if last is None:
        return ""
    end = datetime.fromtimestamp(last, tz=start.tzinfo)
    hours = (end - start).total_seconds() / 3600.0
    return f"{hours:.2f}" if hours >= 0 else ""


#: What each ``stopped_because`` value means for the next scale-up decision. The CSV keeps
#: the bare word because it is a value a query filters on; the rendered table spends the
#: line, because a reader looking at `LEADERBOARD.md` is deciding whether to buy this run
#: more epochs and the word alone does not answer that.
_STOP_REASON_WORDS: dict[str, str] = {
    "budget": "it ran every epoch we gave it, so the curve was cut off by our allowance and more epochs are ours to buy",
    "early_stop": "the loop stopped it: the validation MARD stopped improving past the best epoch, so more epochs buy nothing",
    "incomplete": "it stopped short of its budget while still improving -- killed, pre-empted or crashed -- so the curve says nothing about headroom",
}


def _last_gain_words(gain: str) -> str:
    """``+0.14`` as "0.14 better", so the sign never has to be interpreted.

    A falling MARD is progress, which means the raw difference between two epochs reads
    backwards unless the direction is spelled out. The stored cell is already signed so
    that positive is better; this turns that into the word.
    """
    try:
        value = float(gain)
    except ValueError:
        return gain
    if value == 0:
        return "nothing: the last epoch matched the one before it"
    return f"{abs(value):.4f}".rstrip("0").rstrip(".") + (" better" if value > 0 else " worse")


def read_curve_shape(
    base: Path, records: list[dict[str, str]], meta: dict[str, Any]
) -> dict[str, str]:
    """``best_epoch``, ``stopped_because``, ``last_gain``, ``epoch_minutes``, ``train_hours``.

    What the run's own training curve says about whether it had anything left to gain,
    and what one more epoch of it would cost. Every value is omitted rather than
    guessed: a trainer that validates nothing contributes no ``best_epoch`` and no
    ``last_gain``, and one that does not time its epochs contributes no minutes and no
    hours, because an unrecorded number is not a number of zero.

    ``last_gain`` is signed so that positive always means the model got better, whatever
    the metric's own direction: it is the previous recorded validation MARD minus the
    last one, so ``0.14`` is an epoch that took MARD from 17.28 down to 17.14, and a
    negative value is an epoch that gave ground. It compares the last two epochs that
    actually *measured* MARD, which on a loop that validates every fifth epoch is not
    the last two epochs that ran.

    ``epoch_minutes`` is the median rather than the mean because the first epoch of a
    run pays for compilation, cache warming and the first pass over the window index,
    and a mean over twelve epochs lets that one-off decide the price of the thirteenth.
    ``train_hours`` sums the same per-epoch seconds and is deliberately *not*
    ``gpu_hours``: the difference between them is the windowing, checkpointing and
    scoring the job also paid for, and a scale-up decision that reads the total as if it
    were all epochs over-prices every extra epoch it is about to buy.
    """
    if not records:
        return {}
    found: dict[str, str] = {}

    mard = _numeric_series(records, _VAL_MARD_COLUMNS)
    best_epoch: int | None = None
    if mard:
        best_epoch = _best_mard_epoch(records, mard)
        found["best_epoch"] = str(best_epoch)
    if len(mard) >= 2:
        gain = mard[-2][1] - mard[-1][1]
        found["last_gain"] = "0" if gain == 0 else f"{gain:+.4f}".rstrip("0").rstrip(".")

    reason = _stopped_because(base, records, meta, best_epoch)
    if reason:
        found["stopped_because"] = reason

    seconds = [value for _, value in _numeric_series(records, _EPOCH_SECONDS_COLUMNS) if value > 0]
    if seconds:
        ordered = sorted(seconds)
        middle = len(ordered) // 2
        median = (
            ordered[middle]
            if len(ordered) % 2
            else (ordered[middle - 1] + ordered[middle]) / 2.0
        )
        found["epoch_minutes"] = f"{median / 60.0:.1f}"
        found["train_hours"] = f"{sum(seconds) / 3600.0:.2f}"
    return found


#: What the trainer's own checkpoint-selection file is called. Every family here writes it
#: on a strict improvement, so its `epoch` is the last epoch whose checkpoint was actually
#: kept, and `monitor` -- where a trainer records one -- is the metric that decided.
_BEST_INFO_FILE = "best_info.json"


def read_trainer_choice(base: Path) -> dict[str, str]:
    """``trainer_best_epoch`` and ``trainer_monitor``, from the run's own ``best_info.json``.

    The second answer to "which epoch won". :func:`_best_mard_epoch` reads the per-epoch
    metrics file and reports the epoch whose validation MARD was best; this reads the file
    the trainer wrote when it last saved a checkpoint, and reports the epoch the trainer's
    own monitor chose. Neither is wrong when they disagree, and they do: the board row for
    ``metabonet_citras_h24_20260919_010040`` reads 11 from the MARD column, where epochs 11
    and 12 tie at 10.45, while that run selects on ``val_loss``, where 12 is better by
    3.5e-6, and its ``best_info.json`` says 12. Recording only one of them left a reader
    trusting whichever file they opened, which is what these columns exist to stop.

    Every value is omitted rather than guessed, and ``monitor`` especially. Three of the four
    writers here do not record one: :mod:`sugar_ultra.trainer` writes the metrics it selected
    on (``mard_60`` and the rest) without naming which of them decided, :mod:`sugar_jepa`
    writes a prose ``criterion`` sentence rather than a metric name, and CITRAS and Chronos
    runs from before the key was added carry an epoch and a ``val_loss`` and nothing else. In
    all three cases reading the trainer's source would tell us what it must have watched, and
    filling the column from that reading would turn a record of what the run wrote down into a
    record of what we believe about its code. The column is the former, so those cells stay
    blank; what a blank covers is stated in ``COLUMNS``.
    """
    candidate = base / _BEST_INFO_FILE
    if not candidate.is_file():
        return {}
    try:
        loaded = json.loads(read_text_tolerant(candidate))
    except (OSError, ValueError):
        return {}
    if not isinstance(loaded, dict):
        return {}
    found: dict[str, str] = {}
    epoch = loaded.get("epoch")
    if isinstance(epoch, bool):
        # `True` is an `int` in Python and would record as epoch 1. A trainer writing a
        # boolean here has written something we cannot read as an epoch, which is a blank.
        epoch = None
    if isinstance(epoch, (int, float)) and float(epoch).is_integer():
        found["trainer_best_epoch"] = str(int(epoch))
    monitor = loaded.get("monitor")
    if isinstance(monitor, str) and monitor.strip():
        found["trainer_monitor"] = monitor.strip()
    return found


def read_run_exposure(run_dir: str | Path | None) -> dict[str, str]:
    """``init``, ``covariates``, ``train_windows``, ``epochs_run``, ``gpu_hours``.

    Same contract as :func:`read_run_config`: never raises, blank when the run
    directory cannot say. Separate so a caller that has the config can ask for
    the exposure alone, and so the derivations above are testable on a dict.
    """
    if not run_dir:
        return {}
    base = resolve_project_path(Path(str(run_dir)))
    meta: dict[str, Any] = {}
    for name in _RUN_CONFIG_FILES:
        candidate = base / name
        if candidate.is_file():
            try:
                loaded = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                loaded = None
            if isinstance(loaded, dict):
                meta = loaded
                break
    if not meta and not base.is_dir():
        return {}
    meta = with_recipe_promoted(meta)
    found: dict[str, str] = {}
    derived_init = derive_init(meta)
    if derived_init:
        found["init"] = derived_init
    covariates = derive_covariates(meta)
    if not covariates and str(meta.get("model_type") or "").strip().lower() == "nf":
        covariates = covariates_from_training_log(base)
    if covariates:
        found["covariates"] = covariates
    # The shared loop records the pool it passes over once per epoch; Ultra draws a
    # fixed ``windows_per_epoch`` from a larger pool, and that draw is what one of its
    # epochs exposes the model to, so it is the same column's answer.
    windows = meta.get("train_samples") or meta.get("train_windows") or meta.get("windows_per_epoch")
    if windows not in (None, ""):
        found["train_windows"] = str(windows)
    records = epoch_records(base, meta)
    epochs_run = str(len(records)) if records else ""
    if epochs_run:
        found["epochs_run"] = epochs_run
    found.update(read_curve_shape(base, records, meta))
    # Read beside `read_curve_shape` rather than inside it: that function answers from the
    # per-epoch metrics file and returns nothing when that file is missing, and a run whose
    # metrics file did not survive can still have the trainer's own answer on disk.
    found.update(read_trainer_choice(base))
    seen = _windows_seen(base, meta, epochs_run)
    if seen:
        found["windows_seen"] = seen
        total = _windows_seen_total(base, meta, seen)
        if total:
            found["windows_seen_total"] = total
    hours = _gpu_hours(base, meta)
    if hours:
        found["gpu_hours"] = hours
    partitions = normalize_partitions(meta.get("train_partitions"))
    if not partitions and str(meta.get("manifest_hash") or "").strip():
        # Every manifest run before --refit existed trained on fit alone; the
        # loader had no other mode. A run with no manifest gets no claim.
        partitions = PARTITIONS_SCREEN
    if partitions:
        found["train_partitions"] = partitions
    return found


def _windows_seen_total(base: Path, meta: dict[str, Any], own: str, depth: int = 0) -> str:
    """``own`` plus every predecessor's exposure through ``init_from``, or blank.

    A warm-started run's own count understates what its weights have seen: one run read
    18 M windows in its own file and 30 M in truth, because ``train.init_from`` pointed at a
    run that had seen 12 M first, and a 0.2 MARD gap was read as a context-length effect when
    it was exposure (2026-09-17). Blank when any link in the chain cannot say, never a partial
    sum presented as a total. Cycles and chains deeper than ten are treated as unknown.
    """
    if not own or depth > 10:
        return ""
    init_from = str(meta.get("init_from") or "").strip()
    if not init_from:
        return own
    prev = resolve_project_path(Path(init_from))
    if prev.is_file():
        prev = prev.parent
    if not prev.is_dir() or prev.resolve() == base.resolve():
        return ""
    prev_meta: dict[str, Any] = {}
    for name in _RUN_CONFIG_FILES:
        f = prev / name
        if f.is_file():
            try:
                loaded = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                loaded = None
            if isinstance(loaded, dict):
                prev_meta = with_recipe_promoted(loaded)
                break
    if not prev_meta:
        return ""
    prev_records = epoch_records(prev, prev_meta)
    prev_own = _windows_seen(prev, prev_meta, str(len(prev_records)) if prev_records else "")
    prev_total = _windows_seen_total(prev, prev_meta, prev_own, depth + 1)
    if not prev_total:
        return ""
    try:
        return str(int(own) + int(prev_total))
    except ValueError:
        return ""


def _windows_seen(base: Path, meta: dict[str, Any], epochs_run: str) -> str:
    """Windows the optimizer consumed over the whole run, or blank.

    Ultra counts them (``windows_seen`` in ``run.json``; it draws a fixed number
    per epoch). The shared loop takes a full pass per epoch, so the count is the
    pool times the epochs that ran. The two are the same unit -- windows fed to
    the optimizer -- which is what makes them comparable in one column.
    """
    run_json = base / "run.json"
    if run_json.is_file():
        try:
            payload = json.loads(run_json.read_text(encoding="utf-8"))
            seen = payload.get("windows_seen") if isinstance(payload, dict) else None
            if seen not in (None, ""):
                return str(int(seen))
        except (OSError, ValueError, TypeError):
            pass
    per_epoch = meta.get("windows_per_epoch") or meta.get("train_samples") or meta.get("train_windows")
    if per_epoch in (None, "") or not epochs_run:
        return ""
    try:
        return str(int(per_epoch) * int(epochs_run))
    except (TypeError, ValueError):
        return ""


def refill_from_runs(rows: list[dict[str, Any]]) -> int:
    """Fill every blank config/exposure column from each row's run directory.

    Returns the number of cells written. Non-blank cells are never touched: a
    value already on the board was either read from the same run or typed on
    purpose, and this is a backfill, not a correction. Run on the machine that
    holds the run directories; on any other machine it fills nothing and says so
    by returning 0.
    """
    filled = 0
    labels = {str(r.get("label", "")) for r in rows}
    by_pred_stem = {
        Path(str(r.get("pred_file", ""))).stem: str(r.get("label", ""))
        for r in rows
        if str(r.get("pred_file", "")).strip()
    }
    for row in rows:
        if not str(row.get("components", "") or "").strip():
            components = components_from_notes(str(row.get("notes", "") or ""))
            if components:
                row["components"] = ";".join(
                    _current_label(c, labels, by_pred_stem) for c in components
                )
                filled += 1
        prov = provenance_from_notes(str(row.get("notes", "") or ""))
        for column, value in prov.items():
            if column in COLUMNS and not str(row.get(column, "")).strip() and value:
                row[column] = value
                filled += 1
        run_dir = row.get("run_dir", "")
        if not run_dir:
            continue
        values = dict(read_run_config(run_dir))
        values.update(read_run_exposure(run_dir))
        for column, value in values.items():
            if column in COLUMNS and not str(row.get(column, "")).strip() and value:
                row[column] = value
                filled += 1
    return filled


#: How the component list was written into ``notes`` before the column existed:
#: ``COMPONENTS (equal weight, in order): A; B; C. Built by ...``
_COMPONENTS_IN_NOTES = re.compile(
    r"COMPONENTS \(equal weight, in order\):\s*(?P<list>[^.]+?)\.(?:\s|$)"
)


def components_from_notes(notes: str) -> list[str]:
    """The component labels a pre-column note states, in order; empty if it states none."""
    m = _COMPONENTS_IN_NOTES.search(notes)
    if not m:
        return []
    return [c.strip() for c in m.group("list").split(";") if c.strip()]


def _current_label(name: str, labels: set[str], by_pred_stem: dict[str, str]) -> str:
    """The label a component carries *now*.

    Labels get rewritten in place (``SugarJepa2-288-lossmard-mv1-s42`` became
    ``SugarJepa2-ctx10h-lossmard-mv1-s42``) while the prediction file keeps its name,
    so a component named after the old label is resolved through the file. A name
    that resolves to nothing is kept as written: it is still what was averaged.
    """
    if name in labels:
        return name
    return by_pred_stem.get(name, name)


def components_of(row: dict[str, str]) -> list[str]:
    """The rows this one was averaged from, or empty for a single run."""
    return [c.strip() for c in str(row.get("components", "") or "").split(";") if c.strip()]

#: Metrics rendered by :func:`render_markdown_table`, with their direction. Public because
#: ``scripts/dashboard.py`` renders the same columns in ``DASHBOARD.md``: a reader who has
#: learned the leaderboard's table has learned the dashboard's, and one edit moves both.
TABLE_METRICS: tuple[tuple[str, str, str], ...] = (
    ("MARD", "MARD ↓", "{:.2f} %"),
    ("DTS_A", "DTS-A ↑", "{:.2f} %"),
    ("RMSE", "RMSE ↓", "{:.2f}"),
    ("MAE", "MAE ↓", "{:.2f}"),
    ("bias", "bias", "{:+.2f}"),
)


def leaderboard_path(path: Path | None = None) -> Path:
    return resolve_project_path(path or LEADERBOARD_PATH)


def read_leaderboard(path: Path | None = None) -> list[dict[str, str]]:
    """Every recorded row, in file order. Missing file means no rows yet."""
    resolved = leaderboard_path(path)
    if not resolved.is_file():
        return []
    with open_text_tolerant(resolved) as handle:   # UTF-8 or Windows-1252, any line ending
        return list(csv.DictReader(handle))


def write_leaderboard(rows: list[dict[str, Any]], path: Path | None = None) -> Path:
    """Write rows sorted by horizon then MARD, so a diff shows rank changes."""
    resolved = leaderboard_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)

    def sort_key(row: dict[str, Any]) -> tuple[int, float, str]:
        try:
            horizon = int(row.get("horizon_min", 0))
        except (TypeError, ValueError):
            horizon = 0
        try:
            mard = float(row.get("MARD", "inf"))
        except (TypeError, ValueError):
            mard = float("inf")
        return horizon, mard, str(row.get("label", ""))

    # LF, not the csv module's CRLF default: a text-mode rewrite of a CRLF file turns a one-cell
    # change into a whole-file diff (2026-09-17).
    with resolved.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(COLUMNS), lineterminator="\n")
        writer.writeheader()
        for row in sorted(rows, key=sort_key):
            writer.writerow({c: row.get(c, "") for c in COLUMNS})
    return resolved


#: How a row's numbers were produced. Rendered as its own column, because a
#: table that does not distinguish these is not comparable -- a zero-shot row
#: and a fine-tuned row are answers to different questions.
MODE_ZERO_SHOT = "zero-shot"
MODE_FINE_TUNED = "fine-tuned"
MODE_TRAINED = "trained"


def infer_mode(corpus: str = "", notes: str = "") -> str:
    """Best guess at a row's mode, for rows recorded before the column existed."""
    text = f"{corpus} {notes}".lower()
    if "fine-tun" in text or "finetun" in text:
        return MODE_FINE_TUNED
    if "zero-shot" in text or "zeroshot" in text:
        return MODE_ZERO_SHOT
    return MODE_TRAINED


def portable_path(value: str, root: Path | None = None, *, strict: bool = True) -> str:
    """A recorded path with the machine stripped off.

    Rows in this file are committed and pushed, so an absolute path writes one
    developer's login and directory layout into shared history -- and it is useless
    to the other two machines anyway, since none of them can follow it. What
    identifies a run is its position in the project, so store that.

    Two things this must not do. It must not follow symlinks before relativising: a run
    reached through a git-ignored link under ``data/output`` is IN the project by that
    path, and resolving the link first sent it outside. And a path genuinely outside the
    project must not be truncated to its basename: that stored a string that looks exactly
    like a run directory and names nothing (F.4, 2026-09-18), which is worse than a blank.
    With ``strict`` it raises and says how to bring the run under the tree; without it
    (free text such as ``notes``) it falls back to the basename as before.
    """
    if not value:
        return value
    text = value.strip()
    if not text.startswith("/") and not (len(text) > 1 and text[1] == ":"):
        return text  # already relative
    base = Path(os.path.abspath(str(root or Path.cwd())))
    candidate = Path(os.path.abspath(text))   # normalise, but never follow links
    try:
        return candidate.relative_to(base).as_posix()
    except ValueError:
        if not strict:
            return candidate.name
        raise ValueError(
            f"{text} is outside the project ({base}), so it cannot be stored without writing a "
            "machine path into the shared board, and truncating it would store a name that "
            "resolves to nothing. Make the other checkout reachable under this tree through two "
            "git-ignored links, one per column that stores a path, and pass both paths through "
            "them: `ln -s <that runs tree> data/output/runs/external/<owner>` for --run-dir and "
            "`ln -s <that submissions tree> data/output/metabonet/external/<owner>` for --pred. "
            "(Both were needed the first time this fired; a recipe naming one sent the recorder "
            "round the loop twice, 2026-09-18.)"
        ) from None


def recorded_train_parquet(value: str, root: Path | None = None) -> str:
    """The `train_parquet` cell as it may be committed: repo-relative in the tree, and
    `outside-repo:<file name>` outside it, the marker `portable_path` in slurm/common.sh writes.

    The run's metadata may hold an absolute path; run directories are not committed, so that is
    its own business. The board is committed. On 2026-09-26 W33.6's settle copied
    `/data/<login>/.../train.parquet` from the inpaint trainer's metadata into four rows of
    leaderboard.csv, and the leak gate refused every commit of the settle chain and the refresh
    (secretary seat). This is applied where the cell is filled, so a trainer that writes the path
    raw cannot leak it however it spells it.
    """
    try:
        return portable_path(value, root or REPO_ROOT, strict=True)
    except ValueError:
        return f"outside-repo:{Path(value).name}"


def train_data_provenance(path: str | Path, root: Path | None = None) -> dict[str, str | int]:
    """Which training parquet a run read, for its run metadata.

    Returns ``train_parquet`` (the path, repo-relative when it lies inside the repository)
    and ``train_parquet_bytes`` (the file's size from ``stat``, no hash). The dashboard uses
    them to show a run that trained on something other than the default
    ``data/input/metabonet/train.parquet``.

    The path goes through `portable_path` with ``strict=True`` and a path outside the tree
    is caught and kept absolute. Neither of `portable_path`'s own behaviours fits here:
    ``strict`` raises, which would stop a run over the spelling of one field, and the lax
    fallback keeps only the basename, which for ``train.parquet`` on a scratch volume would
    read exactly like the default corpus and name nothing (the F.4 shape). Keeping the
    absolute path matches `portable_meta`'s rule for out-of-tree paths.

    A relative ``path`` is taken relative to the current directory, as the trainer opened
    it. Raises ``FileNotFoundError`` if the file does not exist, because a size cannot be
    recorded for a file that was not read.
    """
    absolute = os.path.abspath(str(path))   # normalise, but never follow links
    size = Path(absolute).stat().st_size
    try:
        recorded = portable_path(absolute, root or REPO_ROOT, strict=True)
    except ValueError:
        recorded = absolute
    return {"train_parquet": recorded, "train_parquet_bytes": int(size)}


#: Where a training run writes its resolved configuration. ``sugar_ultra`` and
#: ``cf_jepa`` use ``config.json``; the shared ``metabonet train`` path writes
#: ``tuning_meta.json``. Try both rather than claiming one.
_RUN_CONFIG_FILES: tuple[str, ...] = ("tuning_meta.json", "config.json")


def read_run_config(run_dir: str | Path | None) -> dict[str, str]:
    """The config columns for ``run_dir``, or empty if it cannot be read.

    Never raises: a missing or unreadable run directory means the columns stay
    blank, which is the honest answer. A blank column says "not recorded", and
    that is different from a wrong one -- so nothing is guessed or defaulted
    here, and a run whose metadata is gone stays visibly unprovenanced.
    """
    if not run_dir:
        return {}
    base = resolve_project_path(Path(str(run_dir)))
    for name in _RUN_CONFIG_FILES:
        candidate = base / name
        if not candidate.is_file():
            continue
        try:
            meta = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(meta, dict):
            return {}
        meta = with_recipe_promoted(meta)
        found: dict[str, str] = {}
        for key, column in _CONFIG_KEYS.items():
            value = meta.get(key)
            if value is None or value == "":
                continue
            found[column] = str(value)
        if found.get("train_parquet"):
            found["train_parquet"] = recorded_train_parquet(found["train_parquet"])
        return found
    return {}


_JOB_IN_NOTES = re.compile(r"\bjob=(\d+)\b")


def launch_provenance(job_id: str) -> dict[str, str]:
    """``git_head`` and ``tree_dirty`` for a job, from the launch ledger the launcher wrote.

    `slurm/launch_arm.sh` records at submit the commit the job ran from and whether tracked
    files were modified then (the job runs against the working tree, UV_NO_SYNC=1). The
    ledger lives under ``AGENT_LEDGER_DIR`` (default ``/data/$USER/agent-ledger``) as
    ``launch-YYYY-MM-DD.jsonl``. Blank when no record names the job: a run launched outside
    the launcher has no provenance and must not be given one.
    """
    if not job_id:
        return {}
    root = Path(os.environ.get("AGENT_LEDGER_DIR") or f"/data/{os.environ.get('USER', '')}/agent-ledger")
    if not root.is_dir():
        return {}
    found: dict[str, str] = {}
    for f in sorted(root.glob("launch-*.jsonl")):
        try:
            for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
                if f'"job_id":"{job_id}"' not in line and f'"job_id":{job_id}' not in line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if str(rec.get("job_id")) != str(job_id) or rec.get("event") not in ("submitted", "resumed", "relaunched"):
                    continue
                if rec.get("git_head"):
                    found["git_head"] = str(rec["git_head"])
                if rec.get("tree_dirty") not in (None, ""):
                    found["tree_dirty"] = str(rec["tree_dirty"])
        except OSError:
            continue
    return found


def provenance_from_notes(notes: str) -> dict[str, str]:
    m = _JOB_IN_NOTES.search(notes or "")
    return launch_provenance(m.group(1)) if m else {}


class Blanking(str, Enum):
    """What a re-record does with a column the caller did not supply.

    Replacing a row used to write a blank into every column the command was not told about.
    Re-recording W24.13 that way emptied 28 of them -- run_dir, notes, git_head, seed,
    manifest_hash, every hyperparameter and every exposure number -- while printing four
    "Replaced ... MARD=6.58%" lines and exiting 0 (reported by the secretary seat,
    2026-09-19). The metrics were right, which is what made it dangerous: the line a person
    reads says the row was replaced with the correct numbers, and the loss sits in the
    columns nobody opens until they need them.

    A `str` subclass so a member compares and serialises as the plain word a CLI takes.
    """

    #: Refuse, naming every column that would be emptied and its current value. The default,
    #: because the other two both ASSERT something -- that the old provenance belongs to this
    #: artifact, or that the old value is stale -- and an assertion is the caller's to make.
    REFUSE = "refuse"
    #: Keep the replaced row's value wherever the caller supplied none, and say which columns
    #: were carried. Right for a second pass over the SAME run, which is what the automated
    #: settle chain does; wrong when the label now names a different artifact, and that is
    #: exactly why it is not the default.
    CARRY = "carry"
    #: Write the blanks, which is what this command did before. Clearing a stale column is a
    #: real need; doing it by accident was the bug.
    CLEAR = "clear"


class WouldBlankColumns(ValueError):
    """A re-record would empty columns the existing row has, and nobody said to.

    Carries the columns so a caller can name them rather than re-derive them; the message is
    already the whole story for a CLI that prints it.
    """

    def __init__(self, label: str, horizon: int, columns: dict[str, str]) -> None:
        self.label = label
        self.horizon = horizon
        self.columns = dict(columns)
        listed = "\n".join(f"    {name} = {value[:60]}" for name, value in columns.items())
        super().__init__(
            f"refusing to replace the row for {label!r} at {horizon} min: it would empty "
            f"{len(columns)} column(s) this row already has, and the numbers being replaced "
            f"are correct, so nothing else would look wrong:\n{listed}\n"
            "  Pass the missing values (--run-dir, --notes, --family, --corpus, … carry the "
            "provenance), or --on-blank carry to keep what the old row said, or --on-blank "
            "clear to empty them on purpose."
        )


class Recorded(NamedTuple):
    """What a record did: the file, whether a row was replaced, and what moved."""

    path: Path
    replaced: bool
    #: Columns kept from the replaced row because the caller supplied none.
    carried: tuple[str, ...] = ()
    #: Columns deliberately emptied under ``Blanking.CLEAR``.
    cleared: tuple[str, ...] = ()


def record_result(
    scores: dict[str, Any],
    *,
    label: str,
    family: str = "",
    mode: str = "",
    corpus: str = "",
    run_dir: str = "",
    pred_file: str = "",
    notes: str = "",
    path: Path | None = None,
    on_blank: Blanking | str = Blanking.REFUSE,
    **config: Any,
) -> Recorded:
    """Insert or replace the row for ``(label, horizon)``.

    Replacing rather than appending keeps one row per model per horizon, so the file stays a
    leaderboard instead of a log. Replacement is a REDUCTION unless something stops it: the
    new row is built from what this call was told, so a column the caller did not supply
    lands blank over a column the old row had. ``on_blank`` decides which of the three
    honest answers to that applies; see :class:`Blanking`. The default refuses.
    """
    on_blank = Blanking(on_blank)
    if not label.strip():
        raise ValueError("A recorded result needs a label")
    horizon = int(scores["horizon"])
    row: dict[str, Any] = {
        "label": label.strip(),
        "family": family,
        "mode": (mode or infer_mode(corpus, notes)).strip(),
        "horizon_min": horizon,
        "MARD": f"{float(scores['MARD']):.4f}",
        "DTS_A": f"{float(scores['DTS_A']):.4f}",
        "RMSE": f"{float(scores['RMSE']):.4f}",
        "MAE": f"{float(scores['MAE']):.4f}" if "MAE" in scores else "",
        "bias": f"{float(scores['bias']):.4f}" if "bias" in scores else "",
        **{
            key: f"{float(scores[key]):.4f}" if scores.get(key) not in (None, "") else ""
            for key in POPULATION_COLUMNS
        },
        "n_rows": int(scores["n"]),
        "corpus": corpus,
        "run_dir": portable_path(run_dir),
        "pred_file": portable_path(pred_file),
        "scored_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        # The sidecar writes "run_dir=<path>" into notes as well.
        "notes": _NOTES_ABS_PATH.sub(lambda m: portable_path(m.group(0), strict=False), notes),
    }
    # Config columns come from the run's own metadata. An explicit keyword wins,
    # so a path the recorder cannot read is still describable by hand.
    row.update(read_run_config(row["run_dir"]))
    row.update(read_run_exposure(row["run_dir"]))
    row.update(provenance_from_notes(row["notes"]))
    row.update({k: str(v) for k, v in config.items() if v not in (None, "")})
    # Blank means "not recorded", not "none": a value only lands here when the recorder said
    # so or the run's own metadata did. Defaulting a blank to `none` asserted the
    # comparability-safe value on the one column meant to flag a non-comparable row, and the
    # board's top row carried it for a day (2026-09-18; operator decision 2026-09-19).
    fc = str(row.get("future_cov", "")).strip()
    row["future_cov"] = normalise_future_cov(fc) if fc else ""
    rows = read_leaderboard(path)
    replaced = False
    previous: dict[str, Any] = {}
    kept: list[dict[str, Any]] = []
    for existing in rows:
        same = (
            existing.get("label") == row["label"]
            and str(existing.get("horizon_min")) == str(horizon)
        )
        if same:
            replaced = True
            previous = dict(existing)
            continue
        kept.append(existing)

    # Every column the replaced row filled and this one does not. `scored_at` is excluded
    # because a re-record is supposed to move it, and it always carries a new value anyway.
    losses = {
        name: str(value)
        for name, value in previous.items()
        if name != "scored_at" and str(value).strip() and not str(row.get(name, "")).strip()
    }
    carried: tuple[str, ...] = ()
    cleared: tuple[str, ...] = ()
    if losses:
        if on_blank is Blanking.REFUSE:
            raise WouldBlankColumns(row["label"], horizon, losses)
        if on_blank is Blanking.CARRY:
            row.update(losses)
            carried = tuple(sorted(losses))
        else:
            cleared = tuple(sorted(losses))

    kept.append(row)
    return Recorded(write_leaderboard(kept, path), replaced, carried, cleared)


def best_per_metric(rows: list[dict[str, str]]) -> dict[str, float]:
    """The winning value in each metric column, so a renderer can bold it.

    Which value wins is a property of the metric, not of the table: MARD, RMSE and MAE are
    best lowest, DTS-A is best highest, and bias is best nearest zero because a forecast that
    runs 8 mg/dL low is no better than one that runs 8 mg/dL high. ``scripts/dashboard.py``
    calls this for the same reason it imports :data:`TABLE_METRICS` -- the dashboard's
    rankings and the leaderboard bold the same cells because they ask the same function.
    """
    best: dict[str, float] = {}
    for key, _, _ in TABLE_METRICS:
        values: list[float] = []
        for row in rows:
            try:
                values.append(float(row[key]))
            except (KeyError, TypeError, ValueError):
                continue
        if not values:
            continue
        if key == "bias":
            best[key] = min(values, key=abs)
        elif key == "DTS_A":
            best[key] = max(values)
        else:
            best[key] = min(values)
    return best


def render_markdown_table(
    rows: list[dict[str, str]],
    *,
    horizon: int,
    highlight_best: bool = True,
    masked_sim: Mapping[tuple[str, int], Mapping[str, Any]] | None = None,
) -> str:
    """A markdown table for one horizon, best value per metric in bold.

    ``masked_sim`` is :func:`metabonet.masked_sim_results.masked_sim_summary`; read from
    ``masked_simulation.csv`` when not given, so every caller renders the same two columns.
    """
    from metabonet.masked_sim_results import masked_sim_summary, sim_cell

    if masked_sim is None:
        masked_sim = masked_sim_summary()
    selected = [r for r in rows if str(r.get("horizon_min")) == str(horizon)]
    if not selected:
        return f"_No results recorded at {horizon} minutes._"

    def as_float(row: dict[str, str], key: str) -> float | None:
        try:
            return float(row[key])
        except (KeyError, TypeError, ValueError):
            return None

    best = best_per_metric(selected) if highlight_best else {}

    header = (
        "| Model | Training data (from `train.parquet`) | Trained | Mode | Started from | "
        "Past covariates | Future covariates | "
        + " | ".join(h for _, h, _ in TABLE_METRICS)
        + " | MARD known / new ↓ | DTS-A known / new ↑ | "
        + "Masked simulation MARD, new people ↓ | Masked simulation DTS-A, new people ↑ | "
        + "n | Train windows / epoch | "
        + "Epochs run, of the budget it was given | Best epoch | "
        + "The epoch the trainer itself kept, and the metric it watched | Why it stopped | "
        + "MARD the last epoch gained | Minutes per epoch | Windows seen | Hours inside epochs | GPU-h |"
    )
    divider = "|---" * (len(TABLE_METRICS) + 22) + "|"
    lines = [header, divider]
    for row in sorted(selected, key=lambda r: as_float(r, "MARD") or float("inf")):
        cells = []
        for key, _, fmt in TABLE_METRICS:
            value = as_float(row, key)
            if value is None:
                cells.append("—")
                continue
            text = fmt.format(value)
            if key in best and value == best[key]:
                text = f"**{text}**"
            cells.append(text)
        n_rows = row.get("n_rows", "")
        n_text = f"{int(n_rows):,}" if str(n_rows).isdigit() else str(n_rows)
        mode = row.get("mode") or infer_mode(
            row.get("corpus", ""), row.get("notes", "")
        )
        components = components_of(row)
        # Three different facts, three different words. A blank cell on a trained
        # single run says "not recorded": the run directory did not say. A training
        # column on a zero-shot row or on a blend says "not applicable": no training
        # happened here, so there is nothing that could have been recorded. Neither is
        # ever a dash, which a reader could take for "none".
        family = str(row.get("family", "") or "").strip().lower()
        untrained = mode == MODE_ZERO_SHOT or bool(components) or family in RULE_BASED_FAMILIES
        absent = NOT_APPLICABLE if untrained else NOT_RECORDED
        epochless = NOT_APPLICABLE if untrained or family in EPOCHLESS_FAMILIES else NOT_RECORDED
        if components:
            started = f"mean of {len(components)} rows: " + "; ".join(components)
            past = row.get("covariates", "") or "as its components"
        elif family in RULE_BASED_FAMILIES:
            started = row.get("init", "") or NOT_APPLICABLE
            past = row.get("covariates", "") or NOT_RECORDED
        else:
            started = row.get("init", "") or NOT_RECORDED
            past = row.get("covariates", "") or NOT_RECORDED
        future = future_cov_text(row.get("future_cov", ""), row.get("future_dropout", ""))
        # A demotion a reader must meet where they are already looking. Two rows demoted on
        # W24.C's bolus finding ranked second and third here with nothing saying so, above the
        # best submittable arm, and the harm named was that somebody submits the 14.21.
        # Asked through `is_upper_bound`, so this view and SCALING.md apply ONE rule. Rendering
        # only the declared column was a second mechanism, and the two disagreed: W24.13 was
        # caught in SCALING.md by the basal rule and rendered here unmarked, so 9.84 -- the
        # lowest number on the board -- sat unflagged in the view a reader ranking by MARD
        # opens first, which is what W24.13's own row predicted would happen (launching seat,
        # 2026-09-20, who found it by declaring two other rows). The declared sentence wins
        # when there is one, because a person's reason says more than a composed one.
        demoted = str(row.get("not_a_candidate") or "").strip()
        if not demoted and is_upper_bound(row):
            demoted = ("it announces future basal, which on an automated-insulin-delivery row "
                       "is computed from future CGM through the control loop")
        if demoted:
            future = f"**NOT A CANDIDATE — {demoted}.** Announced: {future}"
        # The same warning in the Model cell, which is where a reader ranking by MARD looks
        # first: the 9.84 upper bound heads its table, and its only warning sat five columns
        # to the right (Anton, 2026-09-25). After the label, so a row is still found by it.
        announced = str(row.get("future_cov") or "").strip().lower() not in ("", "none", FUTURE_NONE)
        # Short, because the header says once what each tag means (Anton, 2026-09-25).
        badge = (" ⛔ upper bound, not submittable" if demoted
                 else " ⚠️ not past-only" if announced
                 else "")
        windows = row.get("train_windows", "")
        windows_text = f"{int(windows):,}" if str(windows).isdigit() else (windows or absent)
        # "12 of 12" and "12 of 30" are the same `epochs_run` and opposite decisions, so
        # the budget travels in the cell beside the count rather than in a column a
        # reader of this table would have to go and find.
        run_text = str(row.get("epochs_run", "") or "").strip()
        budget_text = str(row.get("epochs", "") or "").strip()
        if run_text and budget_text:
            epochs_run = f"{run_text} of {budget_text}"
        else:
            epochs_run = run_text or epochless
        best_epoch = str(row.get("best_epoch", "") or "").strip() or epochless
        # Two honest answers to the same question, so the cell carries the trainer's one
        # beside ours rather than letting a reader assume they agree. Naming the monitor is
        # the point of the cell: "12 by val_loss" against a best epoch of 11 says the two
        # columns were selected on different metrics, which is the whole finding.
        trainer_epoch = str(row.get("trainer_best_epoch", "") or "").strip()
        trainer_monitor = str(row.get("trainer_monitor", "") or "").strip()
        if trainer_epoch and trainer_monitor:
            trainer_pick = f"{trainer_epoch} by {trainer_monitor}"
        elif trainer_epoch:
            trainer_pick = f"{trainer_epoch}, and the run did not record which metric chose it"
        else:
            trainer_pick = epochless
        stopped = _STOP_REASON_WORDS.get(
            str(row.get("stopped_because", "") or "").strip(), ""
        ) or epochless
        gain = str(row.get("last_gain", "") or "").strip()
        gain_text = _last_gain_words(gain) if gain else epochless
        minutes = str(row.get("epoch_minutes", "") or "").strip() or epochless
        seen = row.get("windows_seen", "")
        seen_text = f"{int(seen):,}" if str(seen).isdigit() else (seen or epochless)
        train_hours = str(row.get("train_hours", "") or "").strip() or epochless
        hours = row.get("gpu_hours", "") or (
            NOT_APPLICABLE if family in CPU_ONLY_FAMILIES else absent
        )
        lines.append(
            f"| {row.get('label', '')}{badge} | {training_data_text(row)} | {trained_at(row) or absent} | {mode} | "
            f"{started} | {past} | {future} | "
            + " | ".join(cells)
            + f" | {population_cell(row, 'MARD')} | {population_cell(row, 'DTS_A')}"
            + f" | {sim_cell(masked_sim, row.get('label', ''), horizon, 'MARD')}"
            + f" | {sim_cell(masked_sim, row.get('label', ''), horizon, 'DTS_A')}"
            + f" | {n_text} | {windows_text} | {epochs_run} | {best_epoch}"
            + f" | {trainer_pick} | {stopped}"
            + f" | {gain_text} | {minutes} | {seen_text} | {train_hours} | {hours} |"
        )
    return "\n".join(lines)


#: Every run directory is named ``metabonet_<family>_h24_<YYYYMMDD>_<HHMMSS>``, so a row
#: recorded before ``trained_at`` existed still carries the moment it trained -- in its own
#: ``run_dir``. Reading it there is what backfills the whole board without touching a disk
#: that may be on another machine.
_RUN_STAMP = re.compile(r"_(\d{8})_(\d{6})(?:\b|_)")


def trained_at(row: dict[str, str]) -> str:
    """When this row's model trained, as ``YYYY-MM-DD HH:MM``, or ``""``.

    Three sources, in order: the ``trained_at`` column (the run's own ``start_time``), the
    timestamp in its ``run_dir`` name, and the same timestamp in its prediction file. A row
    that answers none of them has no run directory recorded at all.
    """
    stamp = str(row.get("trained_at", "") or "").strip()
    if stamp:
        stamp = stamp.replace("T", " ").replace("Z", "")
        return stamp[:16]
    for key in ("run_dir", "pred_file"):
        m = _RUN_STAMP.search(str(row.get(key, "") or ""))
        if m:
            day, clock = m.group(1), m.group(2)
            return f"{day[:4]}-{day[4:6]}-{day[6:]} {clock[:2]}:{clock[2:4]}"
    return ""


def is_refit_row(row: dict[str, str]) -> bool:
    """A row trained on the tuning partitions as well as ``fit``."""
    partitions = normalize_partitions(row.get("train_partitions", "")).lower()
    return bool(partitions) and partitions != PARTITIONS_SCREEN


#: What each training pool of ``manifest_v1`` is, in words a reader of one table cell can
#: use without opening `common.manifest`. The manifest is frozen (content hash
#: ``a9f1c6b53bf8cae1``), so these fractions do not drift.
PARTITION_WORDS: dict[str, str] = {
    PARTITIONS_SCREEN: ("`fit` of `train.parquet` — the first 70 % of each of the 1,356 "
                        "training people's time"),
    PARTITIONS_REFIT: ("`fit` + `tune_known` of `train.parquet` — the first 85 % of each "
                       "of the 1,356 training people's time"),
}

#: Rows recorded before ``manifest_v1`` existed name their training pool in ``corpus`` only.
LEGACY_CORPUS_WORDS: dict[str, str] = {
    "metabonet train 0.5": ("half of `train.parquet`, drawn before `manifest_v1` existed, so "
                            "not the same people as the manifest rows"),
    "metabonet train": ("`train.parquet` before `manifest_v1` existed; which part of it is "
                        "not recorded"),
    "unverified (shipped 1.0)": ("not recorded — a shipped checkpoint whose training data "
                                 "nobody has verified"),
}


def training_data_text(row: dict[str, str]) -> str:
    """What a row's model was fitted on, as one cell of LEADERBOARD.md, led by a warning when
    the run recorded a training file or a manifest other than the default."""
    base = _training_data_words(row)
    flags = data_sources.warnings(data_sources.run_sources(
        {"train_parquet": row.get("train_parquet", "") or "",
         "manifest_hash": row.get("manifest_hash", "") or ""}, REPO_ROOT))
    return "; ".join([*flags, base]) if flags else base


def _training_data_words(row: dict[str, str]) -> str:
    """What a row's model was fitted on, in the default corpus's words.

    Every row on the board is scored on the same test set, so this is the column that
    differs, and until 2026-09-25 it was only implied by which table a row sat in. That
    placement was wrong for 72 rows (see `normalize_partitions`), and a reader could not
    see it from the row itself.
    """
    family = str(row.get("family", "") or "").strip().lower()
    if components_of(row) or family == "blend":
        return "as its components — a mean of scored rows, nothing refitted"
    mode = row.get("mode") or infer_mode(row.get("corpus", ""), row.get("notes", ""))
    if mode == MODE_ZERO_SHOT:
        return ("nothing from `train.parquet` — zero-shot: released weights applied to the "
                "test windows with no MetaboNet fitting")
    if family == "naive" or mode == "baseline":
        return "nothing — a baseline that fits no weights"
    partitions = normalize_partitions(row.get("train_partitions", ""))
    if partitions:
        return PARTITION_WORDS.get(partitions, f"`{partitions.replace(',', '` + `')}` of `train.parquet`")
    corpus = str(row.get("corpus", "") or "").strip()
    if corpus in LEGACY_CORPUS_WORDS:
        return LEGACY_CORPUS_WORDS[corpus]
    if corpus == "manifest_v1":
        return "`train.parquet` under `manifest_v1`; which partitions is not recorded"
    return NOT_RECORDED


#: What a blank provenance or exposure cell says in the rendered table.
NOT_RECORDED: str = "not recorded"
#: What a training column says on a row where no training happened -- a zero-shot
#: checkpoint, or a blend or seed average of other rows. Distinct from NOT_RECORDED on
#: purpose: "not recorded" tells a reader the record was lost, and here there was never
#: anything to record.
NOT_APPLICABLE: str = "not applicable"

#: The horizon the live board ranks on, and therefore the horizon the end-to-end JEPA
#: table ranks on. ``scripts/ledger.py`` spells the same fact as ``HORIZON = "60"``; both
#: views ask this constant so a 30-minute MARD cannot head a 60-minute ranking.
RANK_HORIZON: str = "60"

#: Families whose scored row is a true JEPA forecaster: encoder, predictor and decoder
#: together, producing a glucose forecast. SugarJepa2 is not in this set -- it uses the
#: encoder as a stream and deletes the pretrained predictor. Pretraining families
#: (``jepa-mn``, ``cfjepa-sigreg-mn``) produce no MARD and cannot enter a ranking.
END_TO_END_JEPA_FAMILIES: frozenset[str] = frozenset({
    "jepa_forecaster",
    "cfjepa_covariate_forecaster",
    "covariate_jepa_forecaster",
})

#: Label prefixes that name the same two families when a row predates the ``family``
#: column or left it blank. Matched at the start of the label, case-insensitive.
END_TO_END_JEPA_LABEL_PREFIXES: tuple[str, ...] = (
    "jepaforecaster-",
    "covariatejepaforecaster-",
)

#: Tokens that mark a frozen-cache diagnostic rather than an end-to-end forecast.
#: ``screen250k`` and ``pool2600k`` are the cache sizes; the three ``*probe`` tokens are
#: the decoder / predictor / encoder screens that ride on those caches. They fit a
#: readout on cached windows with the encoder frozen, which is a different experiment
#: from jointly training the three parts on the full corpus.
JEPA_CACHE_SCREEN_TOKENS: frozenset[str] = frozenset({
    "screen250k",
    "pool2600k",
    "decoderprobe",
    "predictorprobe",
    "encoderprobe",
})

#: Five-minute samples, the grid every MetaboNet window is already on. Used only to
#: turn ``input_steps`` into hours in the JEPA table; the dashboard has the same
#: conversion as ``STEP_MINUTES``.
_JEPA_STEP_MINUTES: int = 5


class JepaCombo(NamedTuple):
    """The three JEPA parts a scored end-to-end row used, plus the history it read.

    Produced by :func:`jepa_combo`. Tests pin these field names because
    :func:`render_end_to_end_jepa_section` reads them; a renamed field with no
    producer change is how a table silently blanks a column.
    """

    label: str
    encoder: str
    decoder: str
    predictor: str
    history: str


def _jepa_label_tokens(label: str) -> tuple[str, ...]:
    """Hyphen-separated pieces of a run label, lowercased, empty tokens dropped."""
    return tuple(piece for piece in str(label or "").strip().lower().split("-") if piece)


def is_end_to_end_jepa(row: Mapping[str, Any]) -> bool:
    """Is this row a full-corpus JEPA encoder + predictor + decoder forecast?

    True for ``jepa_forecaster`` and the covariate twin. False for SugarJepa2 (the
    predictor is discarded), for pretraining runs (no forecast), and for the frozen-
    cache screens that fit a decoder on 250,000 or 2,600,000 cached windows with the
    encoder frozen. A blank ``family`` is recovered from the label prefix, because
    several early rows were recorded before that column was filled.
    """
    label = str(row.get("label") or "").strip()
    tokens = set(_jepa_label_tokens(label))
    # A cache rebuilt under a new version keeps its size token with a suffix (screen250kv3).
    if any(re.sub(r"v\d+$", "", tok) in JEPA_CACHE_SCREEN_TOKENS for tok in tokens):
        return False
    family = str(row.get("family") or "").strip().lower()
    if family in END_TO_END_JEPA_FAMILIES:
        return True
    low = label.lower()
    return any(low.startswith(prefix) for prefix in END_TO_END_JEPA_LABEL_PREFIXES)


def _jepa_steps(row: Mapping[str, Any], tokens: tuple[str, ...]) -> int | None:
    """History length in steps, from ``input_steps`` or a ``ctxN`` label token."""
    raw = str(row.get("input_steps") or "").strip()
    steps: int | None
    try:
        steps = int(raw) if raw else None
    except ValueError:
        steps = None
    if steps is None:
        for tok in tokens:
            matched = re.fullmatch(r"ctx(\d+)", tok)
            if matched:
                steps = int(matched.group(1))
                break
    return steps if steps and steps > 0 else None


def _jepa_history(row: Mapping[str, Any], tokens: tuple[str, ...]) -> str:
    """How much history the row read, from ``input_steps`` or a ``ctxN`` label token."""
    steps = _jepa_steps(row, tokens)
    if steps is None:
        return NOT_RECORDED
    hours = steps * _JEPA_STEP_MINUTES / 60
    shown = f"{hours:.0f} h" if abs(hours - round(hours)) < 0.05 else f"{hours:.1f} h"
    return f"{shown} ({steps} steps)"


def _jepa_encoder(tokens: tuple[str, ...], *, family: str, init: str, steps: int | None = None) -> str:
    """Which pretrained encoder this forecast started from, in words.

    The most specific corpus-and-objective token wins: W21.8's online-target SIGReg
    encoder, W21.5's EMA forward-target encoder and W21.1's block-mask encoder share
    a ``jepaMetaboNet`` prefix, and naming the prefix alone would make the three
    identical. Covariate rows name the regulariser instead (VISReg / SIGReg). A
    ``scratch`` init or a ``randinit`` token is a random encoder. Anything else that
    only says ``jepa:encoder_best.pt`` is a pretrained encoder whose pretrain the
    label did not name.
    """
    token_set = set(tokens)
    if "jepametabonetforwardsigreg" in token_set:
        # The label names the recipe, not the pretrain context. W21.8 was pretrained on
        # 288 steps; a forecaster reading 864 can only have started from W21.44, the same
        # recipe pretrained on 72 h, which is the pretrain W21.45 is gated on.
        if steps == 864:
            return ("MetaboNet forward-target encoder with an online target and SIGReg, "
                    "pretrained on 72 h of history (W21.44)")
        return ("MetaboNet forward-target encoder with an online target and SIGReg, "
                "no EMA copy (W21.8)")
    if "jepametabonetforward" in token_set:
        return "MetaboNet forward-target encoder with an EMA target (W21.5)"
    if "jepametabonet" in token_set:
        return "MetaboNet block-mask encoder (W21.1)"
    if family in {"cfjepa_covariate_forecaster", "covariate_jepa_forecaster"}:
        if "visreg" in token_set:
            return "72 h covariate encoder under VISReg"
        if "sigreg" in token_set:
            return "72 h covariate encoder under SIGReg"
    if "randinit" in token_set or init.strip().lower() == "scratch":
        return "random initialisation, no pretrained encoder"
    if init.lower().startswith("jepa:"):
        return "pretrained JEPA encoder (which pretrain the label does not name)"
    return NOT_RECORDED


def _jepa_decoder(tokens: tuple[str, ...], *, family: str) -> str:
    """Which glucose decoder this forecast used.

    The family default for ``jepa_forecaster`` is the position-wise MLP
    (``FORECASTER_DEFAULTS['jepa_decoder'] == 'mlp'``); a label that does not name a
    decoder used that default, which is a fact about the constructor rather than a
    guess about a run. ``attndecoder`` and ``lineardecoder`` override it. The
    covariate family has its own specialized readout.
    """
    token_set = set(tokens)
    is_glucose_jepa = family == "jepa_forecaster" or "jepaforecaster" in token_set
    is_covariate = (
        family in {"cfjepa_covariate_forecaster", "covariate_jepa_forecaster"}
        or "covariatejepaforecaster" in token_set
    )
    if "attndecoder" in token_set:
        return ("attentive decoder: Transformer blocks over the context latents and "
                "the predicted ones together")
    if "lineardecoder" in token_set:
        return "one linear map per predicted latent"
    if "mlpdecoder" in token_set or is_glucose_jepa:
        return ("position-wise MLP (96 to 256 to one patch), which reads each predicted "
                "latent on its own and never looks back at the context")
    if is_covariate:
        return ("specialized glucose decoder: a 256-wide MLP over concatenated encoder "
                "and predictor latents")
    return NOT_RECORDED


def _jepa_predictor(tokens: tuple[str, ...], *, init: str, family: str) -> str:
    """Which latent predictor this forecast used, including depth and width when named."""
    token_set = set(tokens)
    parts: list[str] = []
    init_low = init.lower()
    if "randpredictor" in token_set or "random_predictor" in init_low:
        parts.append("randomly initialised; the pretrained predictor was discarded")
    elif "latentfrozen" in token_set:
        parts.append("pretrained predictor, frozen while the decoder fitted")
    elif "latentdynamics" in token_set:
        parts.append("pretrained predictor adapted against frozen future embeddings, then frozen")
    elif "predictor_best.pt" in init_low or family in END_TO_END_JEPA_FAMILIES:
        parts.append("pretrained predictor, fine-tuned with the encoder")
    elif init_low.startswith("jepa:"):
        parts.append("pretrained predictor, fine-tuned with the encoder")
    else:
        parts.append(NOT_RECORDED)

    extra_blocks = None
    width = None
    for tok in tokens:
        matched = re.fullmatch(r"pred(\d+)blocks", tok)
        if matched:
            extra_blocks = int(matched.group(1))
        matched = re.fullmatch(r"predwidth(\d+)", tok)
        if matched:
            width = int(matched.group(1))
    # Unlabeled ``jepa_forecaster`` rows use the family default: two blocks, width 48
    # (W21.7's recipe, and ``jepa_pred_layers=2`` / a narrow ``pred_dim`` in the
    # constructor). Naming the default is what lets a four-block or width-96 row
    # show as a different combination rather than as a longer sentence next to a
    # blank.
    is_glucose_jepa = family == "jepa_forecaster" or "jepaforecaster" in token_set
    if is_glucose_jepa:
        blocks = extra_blocks if extra_blocks is not None else 2
        parts.append(f"{blocks} predictor blocks")
        parts.append(f"width {width if width is not None else 48}")
    else:
        if extra_blocks is not None:
            parts.append(f"{extra_blocks} predictor blocks")
        if width is not None:
            parts.append(f"width {width}")
    if "hepa" in token_set:
        parts.append("horizon-conditioned (HEPA)")
    if "intable" in token_set:
        parts.append("forecast patches sit inside the pretrained positional table")
    return ", ".join(part for part in parts if part)


def jepa_combo(row: Mapping[str, Any]) -> JepaCombo:
    """Encoder, decoder and predictor of one end-to-end JEPA row, as a reader needs them."""
    label = str(row.get("label") or "").strip()
    tokens = _jepa_label_tokens(label)
    family = str(row.get("family") or "").strip().lower()
    init = str(row.get("init") or "").strip()
    return JepaCombo(
        label=label,
        encoder=_jepa_encoder(tokens, family=family, init=init, steps=_jepa_steps(row, tokens)),
        decoder=_jepa_decoder(tokens, family=family),
        predictor=_jepa_predictor(tokens, init=init, family=family),
        history=_jepa_history(row, tokens),
    )


#: Every inpainting row's label opens with this word. An inpainting model reads the glucose
#: that returns after the annual file's hidden window as well as the past, so its number is
#: not a forecast and must never be ranked against one (Anton, 2026-09-26).
INPAINT_LABEL_PREFIX: str = "INPAINT"


def is_inpainting_row(row: Mapping[str, Any]) -> bool:
    """Does this row read glucose from after the hidden window? Decided by its label."""
    return str(row.get("label") or "").strip().upper().startswith(INPAINT_LABEL_PREFIX)


INPAINT_SECTION_HEADING: str = "## Inpainting: models that also read glucose after the gap"

INPAINT_SECTION_INTRO: str = (
    "These rows fill the annual competition's four-hour hidden window from both sides: they "
    "read the past, the insulin recorded inside the window, and the glucose that returns 4 h "
    "5 min after the origin. That is more information than any forecaster is given, so no "
    "forecasting table above carries them. The first table below sets them beside the best "
    "forecasters on the four-horizon average, because that is what says what the returning "
    "glucose is worth; the per-horizon tables after it compare them only with each other and "
    "with interpolation across the gap, which is the floor. Every label here opens with "
    "`INPAINT`. The reasoning and the literature are in "
    "[the inpainting reading](../INPAINTING.md)."
)

#: How many forecasters of each kind the comparison table shows beside the inpainters.
COMPARISON_REFERENCES_PER_KIND: int = 3

COMPARISON_HEADING: str = (
    "### MARD at the four scored points and their average: the inpainters beside the best forecasters"
)

COMPARISON_INTRO: str = (
    "The annual competition scores four cells after every origin, the glucose at 30, 60, 90 and "
    "120 minutes, and ranks on their average; the sandbox board's default view averages the same "
    "four. Each origin contributes one cell at each point, so the Average column is also the MARD "
    "over every scored cell taken together. The table gives both blocks for every inpainting row "
    "and, for reference, the three best forecasters of each kind: those that read the insulin "
    "inside the window, those that read announced carbohydrates, and those that read only the "
    "past. It is the one table where an inpainter and a forecaster sit together, because the "
    "question it answers is what the glucose after the gap buys over what a forecaster can be "
    "given; it is not a ranking for choosing a forecaster. The sandbox block is scored on the "
    "board's 2,648,987 rows at each point. The masked-simulation block is the annual situation on "
    "its 33 new people, averaged over both realizations, and rests on about 930 origins a "
    "realization, so it is much noisier. The best value in each column is in bold. The annual "
    "file keeps the pump's insulin inside the hidden window and has no carbohydrate amounts, so a "
    "forecaster that reads future insulin is admissible there, although on the sandbox it is an "
    "upper bound."
)


def _future_channels(
    row: Mapping[str, Any],
    by_label: Mapping[str, Mapping[str, Any]],
    seen: frozenset[str] = frozenset(),
) -> set[str]:
    """The announced-future channels a row read; a blend's are the union of its components'."""
    channels = {
        c.strip().lower() for c in str(row.get("future_cov") or "").split(",") if c.strip()
    } - {FUTURE_NONE}
    label = str(row.get("label") or "")
    for component in components_of(dict(row)):
        if component in seen or component == label or component not in by_label:
            continue
        channels |= _future_channels(by_label[component], by_label, seen | {label})
    return channels


def _comparison_kind(row: Mapping[str, Any], channels: set[str]) -> tuple[str, str]:
    """``(kind, what the row reads)`` for the comparison table, in the reader's words."""
    if is_inpainting_row(row):
        if "interpolation" in str(row.get("label") or "").lower():
            return ("floor", "the last reading before the window and the first after it; "
                             "no weights, the floor")
        label = str(row.get("label") or "")
        meal = (", the meal flag" if "meal_flag" in label
                else ", the carbohydrate grams inside and around the window" if "carbgrams" in label
                else "")
        if "-0h_post-" in label:  # the ablation: both-way attention, but nothing after the gap
            return ("inpainter", f"the past and the insulin inside the hidden window{meal}, "
                                 "but none of the glucose after it")
        return ("inpainter", f"the past, the insulin inside the hidden window{meal}, and the glucose "
                             "after it")
    if channels & {"basal", "bolus"}:
        named = ", ".join(sorted(channels))
        note = ("; the annual file has the insulin but no carbohydrate amounts"
                if "carbs" in channels else "")
        return ("future insulin", f"the past and the future {named} inside the window{note}")
    if channels:
        return ("announced carbohydrates",
                f"the past and announced future {', '.join(sorted(channels))}, which the "
                "annual file does not have")
    return ("past-only", "the past only")


def _four_point_entries(
    rows: list[dict[str, str]],
    masked_sim: Mapping[tuple[str, int], Mapping[str, Any]],
    *,
    masked_sim_only: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, str]]]:
    """One entry per label with all four scored points on the sandbox, and ``by_label``.

    Each entry holds the four sandbox MARDs and their average, the new-people and DTS-A
    averages, and the masked simulation's four points and average when it has them. With
    ``masked_sim_only`` an inpainting label scored only on the masked simulation, such as a
    blend, gets an entry too, with no sandbox numbers.
    """
    from metabonet.masked_sim_results import ANNUAL_HORIZONS, annual_average, masked_sim_summary

    # The interpolation floor is recorded under its own method in the gap-fill column, which
    # for an inpainter names nothing it did to its history, so an inpainting label missing
    # from the quoted summary is looked up under that one too.
    floor_summary: list[Mapping[tuple[str, int], Mapping[str, Any]]] = []

    def sim_scores(label: str):
        """(the four per-point scores or None, their average) on the masked simulation."""
        summary = masked_sim
        score = annual_average(summary, label)
        if score is None and label.upper().startswith(INPAINT_LABEL_PREFIX):
            if not floor_summary:
                floor_summary.append(masked_sim_summary(gap_fill="interpolate"))
            summary = floor_summary[0]
            score = annual_average(summary, label)
        if score is None:
            return [None] * len(ANNUAL_HORIZONS), None
        return [summary[(label, h)]["MARD"].value for h in ANNUAL_HORIZONS], score

    by_label = {str(r.get("label") or ""): r for r in rows}

    def number(row: Mapping[str, Any], key: str) -> float | None:
        try:
            return float(row[key])
        except (KeyError, TypeError, ValueError):
            return None

    per_label: dict[str, dict[int, dict[str, str]]] = {}
    for row in rows:
        try:
            h = int(str(row.get("horizon_min") or ""))
        except ValueError:
            continue
        if h in ANNUAL_HORIZONS and number(row, "MARD") is not None:
            per_label.setdefault(str(row["label"]), {})[h] = row

    entries = []
    for label, at in per_label.items():
        if set(at) != set(ANNUAL_HORIZONS):
            continue

        def mean(key: str) -> float | None:
            values = [number(at[h], key) for h in ANNUAL_HORIZONS]
            return None if any(v is None for v in values) else sum(values) / len(values)

        sim_h, sim = sim_scores(label)
        entries.append({
            "label": label, "row": at[ANNUAL_HORIZONS[0]],
            "mard": mean("MARD"), "mard_new": mean("MARD_new"), "dtsa": mean("DTS_A"),
            "per_h": [number(at[h], "MARD") for h in ANNUAL_HORIZONS], "sim_h": sim_h, "sim": sim,
        })
    if masked_sim_only:
        for label in sorted({key[0] for key in masked_sim}):
            if label in per_label or not label.upper().startswith(INPAINT_LABEL_PREFIX):
                continue
            sim_h, sim = sim_scores(label)
            if sim is None:
                continue
            entries.append({"label": label, "row": {"label": label},
                            "mard": None, "mard_new": None, "dtsa": None,
                            "per_h": [None] * len(ANNUAL_HORIZONS), "sim_h": sim_h, "sim": sim})
    return entries, by_label


def render_inpainting_comparison(
    inpainting: list[dict[str, str]],
    forecasters: list[dict[str, str]],
    *,
    masked_sim: Mapping[tuple[str, int], Mapping[str, Any]],
    per_kind: int = COMPARISON_REFERENCES_PER_KIND,
) -> str:
    """Every inpainter and the best forecasters of each kind on the four-horizon average.

    A row enters with all four horizons recorded on the sandbox, or, for an inpainting blend
    that exists only on the masked simulation, with all four there. Sorted by the sandbox
    average, and rows with no sandbox number follow in masked-simulation order.
    """
    from html import escape

    from metabonet.masked_sim_results import ANNUAL_HORIZONS

    entries, by_label = _four_point_entries(inpainting + forecasters, masked_sim, masked_sim_only=True)
    for e in entries:
        e["kind"], e["reads"] = _comparison_kind(e["row"], _future_channels(e["row"], by_label))
    shown = [e for e in entries if e["kind"] in ("inpainter", "floor")]
    for kind in ("future insulin", "announced carbohydrates", "past-only"):
        ranked = sorted((e for e in entries if e["kind"] == kind and e["mard"] is not None),
                        key=lambda e: e["mard"])
        shown += ranked[:per_kind]
    if not shown:
        return "_No row has all four horizons recorded yet._"
    shown.sort(key=lambda e: (e["mard"] is None,
                              e["mard"] if e["mard"] is not None else e["sim"].value))
    lead = [("Model", lambda e: escape(e["label"]) + _sight_badge(e["row"], by_label)),
            ("Trained", lambda e: escape(_trained_day(e["row"]))),
            ("Kind", lambda e: escape(e["kind"])), ("What it reads", lambda e: escape(e["reads"]))]
    return _four_point_html(shown, [f"{h} min" for h in ANNUAL_HORIZONS], lead)


def _trained_day(row: Mapping[str, Any]) -> str:
    """The day a row's model started training, from :func:`trained_at`, for a date column."""
    stamp = trained_at(dict(row))
    return stamp[:10] if stamp else "not recorded"


INPAINT_TEST_SETS_HEADING: str = (
    "### Every inpainter on the three test sets, filling the gap and forecasting"
)

INPAINT_TEST_SETS_INTRO: str = (
    "Anton asked on 2026-10-04 that every inpainter be shown on all three test sets, both filling "
    "the gap and forecasting, wherever the architecture can forecast. Each cell is the average MARD "
    "over 30, 60, 90 and 120 minutes, in per cent, lower is better. *Inpaint* is the annual "
    "geometry: the model reads the history, the insulin inside the hidden window and the glucose "
    "after it. *Forecast* keeps the origin reading and its history and removes every later glucose, "
    "basal, bolus and carbohydrate value, so the model is a forecaster for that pass. The sandbox "
    "is `test.parquet` against the live board's targets, given for everyone and for the people who "
    "are not in `train.parquet`; the masked simulation is quoted on its new people averaged over "
    "both realizations; everyone in the corrected iLet pair is new. A model that reads carbohydrate "
    "amounts is served the meal grams in both modes. The interpolation floors cannot forecast, "
    "because they need the reading after the gap. A cell that says *not measured yet* is filled by "
    "`scripts/backfill_inpaint_eval.py`, and every inpainter job fills its own row when it ends; the "
    "rows behind the cells are in [inpaint_eval.csv](inpaint_eval.csv)."
)


def _ilet_inpaint_fallback() -> dict[str, float]:
    """Inpainting averages on the corrected iLet pair from the request runs R.4 and R.7."""
    out: dict[str, float] = {}
    for name in ("additional_eval.csv", "additional_eval_r7.csv"):
        path = resolve_project_path(Path("docs/metabonet/results") / name)
        if not path.exists():
            continue
        for r in csv.DictReader(open_text_tolerant(path)):
            label = str(r.get("label") or "")
            if label.upper().startswith(INPAINT_LABEL_PREFIX):
                try:
                    out[label] = float(r["mard_avg"])
                except (KeyError, TypeError, ValueError):
                    continue
    return out


def render_inpainter_test_sets(
    inpainting: list[dict[str, str]],
    *,
    masked_sim: Mapping[tuple[str, int], Mapping[str, Any]],
    eval_rows: list[dict[str, str]] | None = None,
    ilet_fallback: Mapping[str, float] | None = None,
) -> str:
    """One row per inpainter: the sandbox, the masked simulation and iLet, inpainting and forecasting."""
    from html import escape

    from metabonet.inpaint_eval_results import average, read_inpaint_eval

    eval_rows = read_inpaint_eval() if eval_rows is None else eval_rows
    ilet_fallback = _ilet_inpaint_fallback() if ilet_fallback is None else ilet_fallback
    entries, _ = _four_point_entries(inpainting, masked_sim)
    if not entries:
        return "_No inpainting row has all four horizons recorded yet._"
    entries.sort(key=lambda e: e["mard"])
    columns = ("sandbox inpaint", "sandbox inpaint new", "sandbox forecast", "sandbox forecast new",
               "sim inpaint", "sim forecast", "ilet inpaint", "ilet forecast")
    table: list[tuple[dict[str, Any], dict[str, float | None]]] = []
    for e in entries:
        label = e["label"]
        floor = "interpolation" in label.lower()
        sim = e["sim"].value if e["sim"] else average(eval_rows, label, "sim", "inpaint")
        ilet = average(eval_rows, label, "ilet", "inpaint")
        values = {
            "sandbox inpaint": e["mard"], "sandbox inpaint new": e["mard_new"],
            "sandbox forecast": None if floor else average(eval_rows, label, "sandbox", "forward", people="all"),
            "sandbox forecast new": None if floor else average(eval_rows, label, "sandbox", "forward"),
            "sim inpaint": sim,
            "sim forecast": None if floor else average(eval_rows, label, "sim", "forward"),
            "ilet inpaint": ilet if ilet is not None else ilet_fallback.get(label),
            "ilet forecast": None if floor else average(eval_rows, label, "ilet", "forward"),
        }
        table.append((e, values))
    best = {c: min(v[c] for _, v in table if v[c] is not None)
            for c in columns if any(v[c] is not None for _, v in table)}

    def cell(name: str, value: float | None, floor: bool) -> str:
        if value is None:
            if floor and "forecast" in name:
                return "<td>cannot forecast</td>"
            return "<td>not measured yet</td>"
        text = f"{value:.2f}"
        return f"<td><b>{text}</b></td>" if value == best.get(name) else f"<td>{text}</td>"

    lines = [
        "<table>",
        "<thead>",
        "<tr><th rowspan=\"2\">Model</th><th rowspan=\"2\">Trained</th>"
        "<th colspan=\"4\">MetaboNet sandbox test, average MARD % ↓</th>"
        "<th colspan=\"2\">Masked simulation, new people, average MARD % ↓</th>"
        "<th colspan=\"2\">Corrected iLet, average MARD % ↓</th></tr>",
        "<tr><th>Inpaint</th><th>Inpaint, new people</th><th>Forecast</th><th>Forecast, new people</th>"
        "<th>Inpaint</th><th>Forecast</th><th>Inpaint</th><th>Forecast</th></tr>",
        "</thead>",
        "<tbody>",
    ]
    for e, values in table:
        floor = "interpolation" in e["label"].lower()
        cells = [f"<td>{escape(e['label'])}</td>", f"<td>{escape(_trained_day(e['row']))}</td>"]
        cells += [cell(c, values[c], floor) for c in columns]
        lines.append("<tr>" + "".join(cells) + "</tr>")
    lines += ["</tbody>", "</table>"]
    return "\n".join(lines)


def _html_text(text: str) -> str:
    """Markdown prose as HTML cell text: escaped, with code spans and bold kept, because markdown
    is not rendered inside an HTML block."""
    from html import escape

    out = re.sub(r"`([^`]+)`", r"<code>\1</code>", escape(text, quote=False))
    return re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", out)


def _sight_badge(row: Mapping[str, Any], by_label: Mapping[str, Mapping[str, Any]]) -> str:
    """The short tag a forecaster's name carries when it reads the future; none on an inpainter."""
    if is_inpainting_row(row):
        return ""
    channels = _future_channels(row, by_label)
    if str(row.get("not_a_candidate") or "").strip() or "basal" in channels:
        return " ⛔ upper bound, not submittable"
    return " ⚠️ not past-only" if channels else ""


FOUR_POINT_HEADING: str = "## Every model at the four scored points"

FOUR_POINT_INTRO: str = (
    "The board ranks on the average of MARD at 30, 60, 90 and 120 minutes, and so does the annual "
    "competition, so this is the ranking to read first. Each row is one model; the sandbox block "
    "gives its MARD at each point on the 2,648,987 test rows and their average, which is also the "
    "MARD over every scored cell, since each origin contributes one cell at each point. The "
    "masked-simulation block is the same model in the annual situation, on the simulation's 33 new "
    "people averaged over both realizations; it is much noisier and fills as the simulation "
    "reaches a row. Screened and refit rows are separate tables because they saw different data. "
    "The best value in each column is in bold. A row recorded at fewer than four points has no "
    "average and is listed only in the per-horizon tables below, which also carry every row's "
    "training data, cost and provenance. Inpainting rows, which read the glucose after the gap, "
    "are in their own section at the end."
)


def render_four_point_board(
    rows: list[dict[str, str]],
    *,
    masked_sim: Mapping[tuple[str, int], Mapping[str, Any]],
) -> str:
    """The forecasting board as one table per comparison group, four points and their average."""
    from html import escape

    from metabonet.masked_sim_results import ANNUAL_HORIZONS

    forecasters = [r for r in rows if not is_inpainting_row(r)]
    parts = [FOUR_POINT_HEADING, "", FOUR_POINT_INTRO, ""]
    for title, keep in (("Screened on the `fit` partition", lambda r: not is_refit_row(r)),
                        ("Refit on `fit` + `tune_known`, validated on `tune_new`", is_refit_row)):
        group = [r for r in forecasters if keep(r)]
        entries, by_label = _four_point_entries(group, masked_sim)
        partial = len({str(r.get("label") or "") for r in group}) - len(entries)
        parts += [f"### {title}", ""]
        if not entries:
            parts += ["_No row in this group has all four points recorded yet._", ""]
            continue
        entries.sort(key=lambda e: e["mard"])
        lead = [("Model", lambda e: escape(e["label"]) + _sight_badge(e["row"], by_label)),
                ("Trained", lambda e: escape(_trained_day(e["row"]))),
                ("Training data", lambda e: _html_text(_training_data_words(e["row"])))]
        parts += [_four_point_html(entries, [f"{h} min" for h in ANNUAL_HORIZONS], lead), ""]
        if partial > 0:
            parts += [f"{partial} more row{'s' if partial != 1 else ''} in this group "
                      f"{'are' if partial != 1 else 'is'} recorded at fewer than four points and "
                      "appear only in the per-horizon tables below.", ""]
    return "\n".join(parts)


def _four_point_html(shown: list[dict[str, Any]], points: list[str],
                     lead: list[tuple[str, Any]]) -> str:
    """Entries as an HTML table, so each block's heading can span its five columns.

    Markdown tables have no column spans. The table is one HTML block with no blank line inside,
    which is what lets GitHub and the editor preview render it inside LEADERBOARD.md. ``lead`` is
    the columns before the numbers, each a heading and a function from an entry to escaped text.
    """
    columns = {  # name -> (values per shown row, lower is better)
        **{f"sandbox {i}": ([e["per_h"][i] for e in shown], True) for i in range(len(points))},
        "sandbox avg": ([e["mard"] for e in shown], True),
        "new": ([e["mard_new"] for e in shown], True),
        "dtsa": ([e["dtsa"] for e in shown], False),
        **{f"sim {i}": ([e["sim_h"][i] for e in shown], True) for i in range(len(points))},
        "sim avg": ([e["sim"].value if e["sim"] else None for e in shown], True),
    }
    best = {}
    for name, (values, lower) in columns.items():
        present = [v for v in values if v is not None]
        if present:
            best[name] = min(present) if lower else max(present)

    def cell(name: str, value: float | None, note: str = "") -> str:
        if value is None:
            return "<td>not recorded</td>"
        text = f"{value:.2f}{note}"
        return f"<td><b>{text}</b></td>" if value == best.get(name) else f"<td>{text}</td>"

    n = len(points)
    head = "".join(f"<th rowspan=\"2\">{h}</th>" for h, _ in lead)
    lines = [
        "<table>",
        "<thead>",
        f"<tr>{head}<th colspan=\"{n + 1}\">MARD on the sandbox test, % ↓</th>"
        "<th rowspan=\"2\">Average MARD, new people, % ↓</th><th rowspan=\"2\">Average DTS-A, % ↑</th>"
        f"<th colspan=\"{n + 1}\">MARD on the masked simulation, new people, % ↓</th></tr>",
        "<tr>" + "".join(f"<th>{p}</th>" for p in points) + "<th>Average</th>"
        + "".join(f"<th>{p}</th>" for p in points) + "<th>Average</th></tr>",
        "</thead>",
        "<tbody>",
    ]
    for e in shown:
        cells = [f"<td>{fn(e)}</td>" for _, fn in lead]
        if e["mard"] is None:
            cells.append(f"<td colspan=\"{n + 3}\">not scored on the sandbox</td>")
        else:
            cells += [cell(f"sandbox {i}", v) for i, v in enumerate(e["per_h"])]
            cells += [cell("sandbox avg", e["mard"]), cell("new", e["mard_new"]), cell("dtsa", e["dtsa"])]
        sim = e["sim"]
        if sim is None:
            cells.append(f"<td colspan=\"{n + 1}\">not run on it yet</td>")
        else:
            only = "" if len(sim.realizations) >= 2 else f" ({', '.join(sim.realizations)} only)"
            cells += [cell(f"sim {i}", v) for i, v in enumerate(e["sim_h"])]
            cells.append(cell("sim avg", sim.value, only))
        lines.append("<tr>" + "".join(cells) + "</tr>")
    lines += ["</tbody>", "</table>"]
    return "\n".join(lines)


def render_inpainting_section(
    rows: list[dict[str, str]],
    *,
    horizon: str = RANK_HORIZON,
    masked_sim: Mapping[tuple[str, int], Mapping[str, Any]] | None = None,
    forecasters: list[dict[str, str]] | None = None,
    inpaint_eval: list[dict[str, str]] | None = None,
) -> str:
    """The inpainting ranking at every recorded horizon, kept apart from the forecasters,
    after one four-horizon table that sets them beside the best forecasters of each kind."""
    selected = [r for r in rows if is_inpainting_row(r)]
    lines = [INPAINT_SECTION_HEADING, "", INPAINT_SECTION_INTRO, ""]
    if not selected:
        lines.append("_No inpainting model has been recorded yet._")
        return "\n".join(lines)
    if masked_sim is None:
        from metabonet.masked_sim_results import masked_sim_summary

        masked_sim = masked_sim_summary()
    lines += [COMPARISON_HEADING, "", COMPARISON_INTRO, "",
              render_inpainting_comparison(
                  selected, [r for r in (forecasters or []) if not is_inpainting_row(r)],
                  masked_sim=masked_sim),
              "", INPAINT_TEST_SETS_HEADING, "", INPAINT_TEST_SETS_INTRO, "",
              render_inpainter_test_sets(selected, masked_sim=masked_sim, eval_rows=inpaint_eval),
              ""]
    for h in recorded_horizons(selected):
        at_h = [r for r in selected if str(r.get("horizon_min")) == str(h)]
        lines += [f"### Inpainting at {h} minutes after the origin", "",
                  render_markdown_table(at_h, horizon=h, masked_sim=masked_sim), ""]
    return "\n".join(lines)


def end_to_end_jepa_rows(
    rows: list[dict[str, str]],
    *,
    horizon: str = RANK_HORIZON,
) -> list[dict[str, str]]:
    """End-to-end JEPA rows at ``horizon``, best MARD first. Skips rows with no MARD."""
    selected = [
        r for r in rows
        if is_end_to_end_jepa(r)
        and not is_inpainting_row(r)
        and str(r.get("horizon_min") or "").strip() == str(horizon)
        and str(r.get("MARD") or "").strip()
    ]
    return sorted(selected, key=lambda r: float(r["MARD"]))


JEPA_SECTION_HEADING: str = "## Best end-to-end JEPA"

JEPA_SECTION_INTRO: str = (
    "These rows are true JEPA forecasters: a pretrained encoder, a predictor that "
    "rolls the latent forward, and a decoder that reads glucose out of the predicted "
    "latents. They are ranked at 60 minutes, the horizon the board ranks on. A gap "
    "of 0.03 MARD or less is not a result. SugarJepa2 is not in this table — it uses "
    "the encoder as a fourth stream and discards the predictor. Frozen-cache screens "
    "(`screen250k`, `pool2600k`, and the decoder, predictor and encoder probes) are "
    "not in this table either: they fit a readout on cached windows with the encoder "
    "frozen, which is a diagnostic rather than an end-to-end result. The combinatorial "
    "reading of every encoder, regulariser, predictor and decoder combination, including "
    "the rows this table excludes, is "
    "[the end-to-end JEPA analysis](../models/jepa/END_TO_END.md)."
)


def render_end_to_end_jepa_section(
    rows: list[dict[str, str]],
    *,
    horizon: str = RANK_HORIZON,
    masked_sim: Mapping[tuple[str, int], Mapping[str, Any]] | None = None,
) -> str:
    """The end-to-end JEPA ranking: heading, what the table is, then the rows.

    One renderer, asked by ``LEADERBOARD.md`` and by ``DASHBOARD.md``, so the two
    views cannot disagree about which combination won. An empty input still returns
    the heading and a sentence saying none have been recorded, because a missing
    section looks like the family was forgotten.
    """
    from metabonet.masked_sim_results import masked_sim_summary, sim_cell

    if masked_sim is None:
        masked_sim = masked_sim_summary()
    selected = end_to_end_jepa_rows(rows, horizon=horizon)
    lines = [JEPA_SECTION_HEADING, "", JEPA_SECTION_INTRO, ""]
    if not selected:
        lines.append("_No end-to-end JEPA forecast has been recorded yet._")
        return "\n".join(lines)
    header = (
        "| Model | Encoder | Decoder | Predictor | History | "
        "MARD ↓ | DTS-A ↑ | RMSE ↓ | MAE ↓ | MARD known / new ↓ | "
        "Masked simulation MARD, new people ↓ | Masked simulation DTS-A, new people ↑ |"
    )
    divider = "|---" * 12 + "|"
    lines += [header, divider]
    best = best_per_metric(selected)

    def fmt(row: dict[str, str], key: str, pattern: str) -> str:
        raw = str(row.get(key) or "").strip()
        if not raw:
            return NOT_RECORDED
        try:
            value = float(raw)
        except ValueError:
            return NOT_RECORDED
        text = pattern.format(value)
        if key in best and value == best[key]:
            text = f"**{text}**"
        return text

    for row in selected:
        combo = jepa_combo(row)
        lines.append(
            f"| {combo.label} | {combo.encoder} | {combo.decoder} | {combo.predictor} | "
            f"{combo.history} | "
            f"{fmt(row, 'MARD', '{:.2f} %')} | {fmt(row, 'DTS_A', '{:.2f} %')} | "
            f"{fmt(row, 'RMSE', '{:.2f}')} | {fmt(row, 'MAE', '{:.2f}')} | "
            f"{population_cell(row, 'MARD')} | "
            f"{sim_cell(masked_sim, row.get('label', ''), horizon, 'MARD')} | "
            f"{sim_cell(masked_sim, row.get('label', ''), horizon, 'DTS_A')} |"
        )
    return "\n".join(lines)


def recorded_horizons(rows: list[dict[str, str]]) -> list[int]:
    horizons = set()
    for row in rows:
        try:
            horizons.add(int(row["horizon_min"]))
        except (KeyError, TypeError, ValueError):
            continue
    return sorted(horizons)


#: Title and provenance caveat. Kept here, not in the file, so regenerating
#: never silently drops what these numbers are. Column notes live in
#: ``MARKDOWN_GLOSSARY`` and render *after* the tables: the numbers are the
#: page, the decoder is the footnote.
MARKDOWN_HEADER = """# MetaboNet Leaderboard

Local live-set results on the MetaboNet test set (pooled row scoring), generated \
from `docs/metabonet/results/leaderboard.csv`. The scorer writes every row; these \
numbers are not an upload and do not rank us against other teams.

**Test set: every row is scored on the same one.** It is the live board's \
`targets.parquet` from the submission toolkit, for the forecast origins in \
`data/input/metabonet/test.parquet`: 2,648,987 target rows at each horizon. No row \
below is scored on anything else, so the metric columns compare across rows. \
*MARD known / new* splits those rows into people who also appear in `train.parquet` \
and people who do not.

**Training set: `data/input/metabonet/train.parquet`, split by `manifest_v1`** \
(content hash `a9f1c6b53bf8cae1`). The manifest keeps 1,356 people for training and \
holds 369 out whole: 201 in `tune_new`, which chooses epochs and settings, and 168 in \
`confirm_new`, which is spent once after the freeze. `fit` is the first 70 % of each \
training person's time and `tune_known` the next 15 %. The **Training data** column \
says which pool each row's model was fitted on; zero-shot rows were fitted on none. \
It opens in bold when the run recorded a training file or a manifest other than these \
two. Runs record their training file only from 2026-09-25, so an older row is read \
against its manifest hash alone, and a file it never named cannot be checked.

**What this file does not hold.** The *val MARD* that DASHBOARD.md and QUEUE.md show \
while a model trains is computed on `tune_known` or `tune_new` windows cut from \
`train.parquet`, never on the test set, and it does not compare with any number here. \
Diagnostic runs have no row at all: a glucose decoding test such as W21.28 or W21.48 \
decodes the encoder's tokens for the true future, so its number is a ceiling on what the \
latent can carry and not a forecast.

**What the tags after a model name mean.** ⚠️ *not past-only*: the model reads the \
carbohydrates a person announced in advance for every predicted step, which is admissible \
on the board when declared but is never ranked against a past-only row. ⛔ *upper bound, \
not submittable*: the model reads future basal or bolus insulin, which the pump computes \
from future glucose on most of this corpus, so it reads a function of the answer.

A blank provenance cell in a row below — `git_head`, `run_dir`, a hyperparameter — is usually the honest record of a question that could not be asked rather than something nobody typed. [PROVENANCE.md](PROVENANCE.md) says where each of those columns comes from and which of the blanks can still be filled; it was written so that the eleven rows carrying no commit hash do not cost the next reader the investigation they already cost.

<!-- Generated by `glucose metabonet record` / `metabonet leaderboard --write`.
     Do not edit by hand: the next recorded row overwrites this file. -->
"""

MARKDOWN_GLOSSARY = """## How to read a row

Every row is scored on the same 2,648,987 live rows, so the metric columns are \
comparable. The columns after them say what it cost and where the model started: \
two rows with the same MARD are not the same result if one saw six times the data \
or began from a checkpoint the other did not have. A blank CSV cell renders as \
*not recorded* — the run directory did not say, and nothing here is guessed. A \
training column on a zero-shot row, or on a blend or seed average, renders as \
*not applicable* instead, because no training happened for that row. A blend's \
*Started from* cell lists the rows it averaged, in order.

**MARD known / new** and **DTS-A known / new** split the live set into people who \
also appear in `train.parquet` and people the model has never seen. How to read \
the gap, and why the *new* column is the one that predicts the annual \
competition, is in [methodology §1.2](../METHODOLOGY.md#12-development-columns).

**Masked simulation MARD** and **DTS-A, new people** are the same model forecasting the \
annual competition's situation instead of the sandbox's: the IOBP2 people of the test set, \
with four hours of glucose hidden after each forecast origin and those hidden blocks left in \
the history of later origins, the way the organisers masked the annual file \
([MASKED_SIMULATION.md](../data/MASKED_SIMULATION.md)). Each cell is the mean over the two \
realizations at this row's horizon, on the 33 people who are not in `train.parquet`, because \
every annual person is new; a cell scored on one realization says which. The numbers are in \
[`masked_simulation.csv`](masked_simulation.csv), written by \
`scripts/score_masked_simulation.py --record`. Each rests on about 930 origins a \
realization rather than the board's 2.6 million rows, so it is much noisier than the sandbox \
columns beside it, and it never compares with them. *Not run on it yet* means only that the simulation pass has not \
reached the row.

**Training data** is the part of `train.parquet` the row's model was fitted on, \
read from its `train_partitions` cell, or from `corpus` for rows recorded before the \
manifest existed. It is never the test set, which is the same for every row.

**Trained** is when the run started, from its own `tuning_meta.json` \
(`start_time`) or from the timestamp in its run directory's name. It is not \
`scored_at`, which is when somebody recorded the row and can be days later.

**Started from.** `scratch` is a random initialisation. \
`public:<model>@<revision>` is a released checkpoint that has never seen glucose, \
fine-tuned here. `run:<run dir>` is one of our scored runs used as the starting \
weights — a finalist refit does this, so a row that reads `run:` inherits the \
history of the row it names. `jepa:<file>` is a pretrained JEPA encoder under a \
SugarJepa2 forecaster. `trunk:<file>` is a state-event trunk pretrained on other \
cohorts, under a fresh forecasting head. `mean of N rows: …` is a blend or seed \
average of the rows it lists.

**Past covariates** are the channels the model reads beside glucose up to the \
forecast origin (`basal,bolus,carbs`, or `none`). **Future covariates** are \
channels read after the origin; a row that used any is a what-if answer, not a \
forecast, and is promotable only beside its withheld twin. The cell also carries \
the training dropout on that block — the share of training windows whose \
announced horizon was hidden -- because a model trained at 0.5 still forecasts \
where nobody announced anything, one trained at 0 has been taught to expect an \
announcement every time, and the two are not comparable although their channel \
lists match.

**Train windows / epoch**, **epochs run** and **windows seen** are exposure. \
Screening is stride 6 for 12 epochs; Ultra draws a fixed 2 million windows per \
epoch, so its `epochs_run` are not the same unit. Protocol sizes, the refit \
stage, and why a finalist is a single architecture live in \
[methodology §4](../METHODOLOGY.md#4-promotion-and-budget-rules). Whether a \
scored row still has headroom is [SCALING.md](SCALING.md).

**GPU-h** is wall-clock the run held its device, validation included. It is what \
a repeat costs.

Screened and refit rows live in separate tables because they are different \
comparison groups. A number is never read across them.

**Best end-to-end JEPA** is a family ranking, not a second copy of the board. \
It keeps only the rows that jointly train an encoder, a predictor and a decoder, \
and it names those three parts because a mixed leaderboard cannot tell W21.7's \
two-block pretrained predictor from W21.7c's random six-block one. SugarJepa2 \
and the frozen-cache screens are excluded on purpose; they answer different \
questions and live in the horizon tables below. The combinatorial reading is \
[the end-to-end JEPA analysis](../models/jepa/END_TO_END.md).
"""


def render_markdown_document(
    rows: list[dict[str, str]],
    *,
    updated: str | None = None,
) -> str:
    """The whole LEADERBOARD.md: title, tables, then the column glossary."""
    from datetime import date

    from metabonet.masked_sim_results import masked_sim_summary

    masked_sim = masked_sim_summary()
    parts = [MARKDOWN_HEADER]
    inpainting = [r for r in rows if is_inpainting_row(r)]
    rows = [r for r in rows if not is_inpainting_row(r)]
    parts.append(render_four_point_board(rows, masked_sim=masked_sim))
    parts.append("")
    parts.append(render_end_to_end_jepa_section(rows, masked_sim=masked_sim))
    parts.append("")
    horizons = recorded_horizons(rows)
    if not horizons:
        parts.append("\n_No results recorded yet._\n")
    for horizon in horizons:
        at_horizon = [r for r in rows if str(r.get("horizon_min")) == str(horizon)]
        screened = [r for r in at_horizon if not is_refit_row(r)]
        refit = [r for r in at_horizon if is_refit_row(r)]
        parts.append(f"### {horizon}-minute horizon — screened on the `fit` partition\n")
        parts.append(
            "Every row here is scored on the test set named at the top of this file. Its "
            "training pool is `fit` alone, or nothing at all: zero-shot rows, baselines, "
            "blends (whose components may be refits) and rows older than the partition "
            "column also sit here. The **Training data** column says which, row by row. "
            "Rows fitted on `fit` alone were selected on `tune_known` and `tune_new`, or "
            "on `tune_new` alone for the CF-JEPA trainers."
        )
        parts.append("")
        parts.append(render_markdown_table(screened, horizon=horizon, masked_sim=masked_sim))
        parts.append("")
        parts.append(
            f"### {horizon}-minute horizon — refit on `fit` + `tune_known`, "
            "validated on `tune_new`\n"
        )
        parts.append(
            "Rows here trained on `fit` plus `tune_known` (the fitted people's later "
            "time) and were selected on `tune_new`, and they are scored on the same test "
            "set as every other row. They are the candidates we would submit. Compare "
            "them with each other and with the live board, not with the screened table "
            "above: they saw more data."
        )
        parts.append("")
        parts.append(
            render_markdown_table(refit, horizon=horizon, masked_sim=masked_sim)
            if refit
            else "_No refit recorded yet at this horizon._"
        )
        parts.append("")
    parts.append(render_inpainting_section(inpainting, masked_sim=masked_sim, forecasters=rows))
    parts.append("")
    parts.append(render_additional_eval_section())
    parts.append("")
    parts.append(MARKDOWN_GLOSSARY)
    stamp = updated or date.today().isoformat()
    parts.append(f"\n---\n*Last updated: {stamp}*")
    return "\n".join(parts) + "\n"


def render_additional_eval_section() -> str:
    """Render corrected-iLet results as a separate cohort, outside the official board ranks."""
    path = resolve_project_path(ADDITIONAL_EVAL_PATH)
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    except OSError as exc:
        return ("## Additional evaluation: corrected iLet cohort\n\n"
                f"Could not read [`additional_eval.csv`](additional_eval.csv): `{exc}`.")

    def number(value: str) -> str:
        return f"{float(value):.2f}" if value else "—"

    forecasters = [row for row in rows if not row["family"].startswith("inpaint_")]
    inpainters = [row for row in rows if row["family"].startswith("inpaint_")]
    parts = [
        "## Additional evaluation: corrected iLet cohort", "",
        "This section reports scores on the separate corrected iLet masked pair: 3,173 origins "
        "from 88 people. It is not the competition test set and is excluded from the official "
        "rankings and `leaderboard.csv` above.", "",
        "Average MARD is the mean across 30, 60, 90 and 120 minutes. Carb gain is the average "
        "MARD with carbohydrates nulled minus the average with carbohydrates served; positive "
        "values mean the meal grams helped. Full per-horizon carb-ablation results and run "
        "provenance are in [`ADDITIONAL_EVAL.md`](ADDITIONAL_EVAL.md).", "",
        "### Forecasters", "",
        "| Model | MARD 30 / 60 / 90 / 120 | Average MARD | DTS-A average | Carb gain |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in sorted(forecasters, key=lambda item: float(item["mard_avg"])):
        gain = (f"{float(row['null_mard_avg']) - float(row['mard_avg']):+.2f}"
                if row.get("null_mard_avg") else "—")
        parts.append(
            f"| `{row['label']}` | {number(row['mard_30'])} / {number(row['mard_60'])} / "
            f"{number(row['mard_90'])} / {number(row['mard_120'])} | "
            f"{number(row['mard_avg'])} | {number(row['dts_a_avg'])} | {gain} |"
        )
    parts += ["", "### Inpainters", "",
              "These models read glucose after the hidden window, so their scores answer a "
              "different question and are not comparable with the forecasters.", "",
              "| Model | MARD 30 / 60 / 90 / 120 | Average MARD | DTS-A average |",
              "|---|---:|---:|---:|"]
    for row in sorted(inpainters, key=lambda item: float(item["mard_avg"])):
        parts.append(
            f"| `{row['label']}` | {number(row['mard_30'])} / {number(row['mard_60'])} / "
            f"{number(row['mard_90'])} / {number(row['mard_120'])} | "
            f"{number(row['mard_avg'])} | {number(row['dts_a_avg'])} |"
        )
    return "\n".join(parts)


def write_leaderboard_markdown(
    rows: list[dict[str, str]] | None = None,
    *,
    path: Path | None = None,
    csv_path: Path | None = None,
) -> Path:
    """Regenerate ``LEADERBOARD.md`` from the recorded CSV rows.

    Called by ``metabonet record`` so the markdown can never drift from the CSV
    -- it drifted once because recording updated only the CSV, and a table that
    disagrees with its own source is worse than no table.
    """
    if rows is None:
        rows = read_leaderboard(csv_path)
    if path is None and csv_path is not None and leaderboard_path(csv_path) != leaderboard_path(None):
        # The markdown follows the CSV it was rendered from. `record --out scratch.csv` used to
        # leave leaderboard.csv alone and then overwrite the TRACKED LEADERBOARD.md with the one
        # scratch row (2026-09-18): a dry run that destroys the generated view.
        target = leaderboard_path(csv_path).with_name(MARKDOWN_LEADERBOARD_PATH.name)
    else:
        target = resolve_project_path(path or MARKDOWN_LEADERBOARD_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_markdown_document(rows))
    return target


# --------------------------------------------------------------------------
# Runs that never produced a row
# --------------------------------------------------------------------------
#
# A run killed at epoch 2 because the loss went to NaN teaches something exact
# -- this learning rate, on this family, at this context, diverges -- and the
# leaderboard cannot hold it, because there is no submission to score. Under
# `watch the first epochs, fix, resubmit` that is most of what a wave produces,
# so the knowledge with the shortest path to saving a GPU-hour was the only
# knowledge with nowhere to live. It ended up in terminal scrollback, which is
# the thing this module exists to stop.
#
# Separate file, not a leaderboard row with blank metrics: these are not ranked,
# they have no scores, and mixing them would break every comparison the
# leaderboard makes.

ABANDONED_PATH: Path = Path("docs/metabonet/results/abandoned.csv")

#: Why a run was stopped. A closed vocabulary, so the column can be counted --
#: "how often does lr 1e-3 diverge" is a question you can answer by grepping a
#: column and cannot answer by reading prose.
SYMPTOMS: tuple[str, ...] = (
    "diverged",        # loss increasing or NaN
    "flat",            # loss not moving; no learning
    "worse-than-control",  # learning, but below its own control by epoch 2-3
    "oom",             # out of memory
    "too-slow",        # would not finish inside its budget
    "crashed",         # error unrelated to the configuration
    "preempted",       # cluster took the slot; not a finding about the config
)

ABANDONED_COLUMNS: tuple[str, ...] = (
    "label",
    "family",
    "stopped_at_epoch",
    "symptom",
    "observed",
    "loss",
    "lr",
    "epochs",
    "batch_size",
    "input_steps",
    "seed",
    "manifest_hash",
    "run_dir",
    "recorded_at",
    "next_action",
)


def abandoned_path(path: Path | None = None) -> Path:
    return resolve_project_path(path or ABANDONED_PATH)


def read_abandoned(path: Path | None = None) -> list[dict[str, str]]:
    """Every abandoned run, in file order. Missing file means none yet."""
    resolved = abandoned_path(path)
    if not resolved.is_file():
        return []
    with open_text_tolerant(resolved) as handle:   # UTF-8 or Windows-1252, any line ending
        return list(csv.DictReader(handle))


def record_abandoned(
    *,
    label: str,
    symptom: str,
    stopped_at_epoch: int,
    observed: str = "",
    family: str = "",
    run_dir: str = "",
    next_action: str = "",
    path: Path | None = None,
    **config: Any,
) -> tuple[Path, bool]:
    """Insert or replace the abandoned-run entry for ``label``.

    ``observed`` is what was actually seen -- "train loss 0.41 -> nan at step
    900", not "it broke". The configuration is read from the run's own metadata
    so the entry answers *which* settings did this, which is the whole point.
    """
    if not label.strip():
        raise ValueError("An abandoned run needs a label")
    if symptom not in SYMPTOMS:
        raise ValueError(f"symptom must be one of {', '.join(SYMPTOMS)}; got {symptom!r}")
    if stopped_at_epoch < 0:
        raise ValueError("stopped_at_epoch cannot be negative")
    row: dict[str, Any] = {
        "label": label.strip(),
        "family": family,
        "stopped_at_epoch": int(stopped_at_epoch),
        "symptom": symptom,
        "observed": observed,
        "run_dir": portable_path(run_dir),
        "recorded_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "next_action": next_action,
    }
    row.update(read_run_config(row["run_dir"]))
    row.update({k: str(v) for k, v in config.items() if v not in (None, "")})

    rows = read_abandoned(path)
    replaced = any(r.get("label") == row["label"] for r in rows)
    kept = [r for r in rows if r.get("label") != row["label"]]
    kept.append(row)

    resolved = abandoned_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ABANDONED_COLUMNS), lineterminator="\n")
        writer.writeheader()
        for entry in sorted(kept, key=lambda r: str(r.get("recorded_at", ""))):
            writer.writerow({c: entry.get(c, "") for c in ABANDONED_COLUMNS})
    return resolved, replaced


def unpaired_what_if(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """What-if rows with no withheld-covariate twin, at the same horizon.

    A model that conditions on announced carbs must still be usable when nobody
    announced anything -- the covariates are *known*, not *guaranteed*, and a
    model that collapses without them is not deployable however well it scores.
    The evidence for that is the same checkpoint scored twice: once served its
    future covariates, once with them withheld. Both rows therefore share a
    ``run_dir`` and differ in ``future_cov``, which is what this pairs on -- no
    label convention to get wrong, and it cannot be satisfied by a *different*
    model that happens to be past-only.

    Returns the rows that are missing their twin. Empty means every what-if row
    on the board has a measured no-covariate fallback.
    """
    have_none = {
        (r.get("run_dir", ""), str(r.get("horizon_min", "")))
        for r in rows
        if (r.get("future_cov", "") or FUTURE_NONE) == FUTURE_NONE and r.get("run_dir", "")
    }
    missing = []
    for row in rows:
        used = row.get("future_cov", "") or FUTURE_NONE
        if used == FUTURE_NONE:
            continue
        if (row.get("run_dir", ""), str(row.get("horizon_min", ""))) not in have_none:
            missing.append(row)
    return missing
