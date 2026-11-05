#!/usr/bin/env python3
"""Shared filesystem path defaults for the project."""
from __future__ import annotations

from pathlib import Path

# Preferred roots after the data/input + data/output layout adoption.
DEFAULT_INPUT_ROOT: Path = Path("data") / "input"
DEFAULT_OUTPUT_ROOT: Path = Path("data") / "output"
# Single output root for training runs.
# Do not use top-level ``runs/`` as a default destination.
DEFAULT_RUNS_ROOT: Path = DEFAULT_OUTPUT_ROOT / "runs"
DEFAULT_MARKED_RUNS_ROOT: Path = DEFAULT_OUTPUT_ROOT / "marked_runs"

DEFAULT_METABONET_ROOT: Path = DEFAULT_INPUT_ROOT / "metabonet"
DEFAULT_METABONET_TRAIN: Path = DEFAULT_METABONET_ROOT / "train.parquet"
DEFAULT_METABONET_TEST: Path = DEFAULT_METABONET_ROOT / "test.parquet"
DEFAULT_METABONET_SUBMIT_OUT: Path = DEFAULT_OUTPUT_ROOT / "metabonet" / "live_pred_60.parquet"
DEFAULT_METABONET_ANALYSIS_OUT: Path = DEFAULT_OUTPUT_ROOT / "metabonet" / "error_analysis"
DEFAULT_CACHE_ROOT: Path = Path("data") / "cache"
DEFAULT_METABONET_AUTH_CACHE: Path = DEFAULT_CACHE_ROOT / "metabonet" / "auth.json"

# Tracked starting checkpoints (not gitignored; unlike ``data/``).
DEFAULT_FIXTURES_ROOT: Path = Path("fixtures")
DEFAULT_CHECKPOINTS_ROOT: Path = DEFAULT_FIXTURES_ROOT / "checkpoints"
DEFAULT_SUGAR_ONE_CHECKPOINT: Path = DEFAULT_CHECKPOINTS_ROOT / "sugar_one_1.0"
DEFAULT_JEPA_ZOO_ROOT: Path = DEFAULT_FIXTURES_ROOT / "jepa_zoo"
DEFAULT_SUGAR_JEPA_288_CHECKPOINT: Path = (
    DEFAULT_JEPA_ZOO_ROOT / "forecasters" / "sugar_jepa-288"
)
DEFAULT_JEPA_288_ENCODER: Path = (
    DEFAULT_JEPA_ZOO_ROOT / "encoders" / "jepa-288" / "encoder_best.pt"
)
DEFAULT_METABONET_JEPA_SUBMIT_OUT: Path = (
    DEFAULT_OUTPUT_ROOT / "metabonet" / "live_pred_60_jepa288.parquet"
)
# Legacy relative prefixes rewritten to the current layout (metadata, registries, CLIs).
_LEGACY_PREFIX_REWRITES: tuple[tuple[str, str], ...] = (
    ("marked_runs/", "data/output/marked_runs/"),
    ("runs/", "data/output/runs/"),
)

# Exact top-level fixture folders (match the name or name/).
_LEGACY_DIR_REWRITES: tuple[tuple[str, str], ...] = (
    ("test_model_sugar_one", "fixtures/checkpoints/sugar_one_1.0"),
)


def normalize_relpath_text(path_value: str | Path) -> str:
    """Normalize separators and strip a leading ``./`` for prefix matching."""
    return str(path_value).replace("\\", "/").lstrip("./")


def rewrite_legacy_relpath(path_value: str | Path) -> Path:
    """Rewrite a known legacy project-relative path to the current layout.

    Paths that are already under the new layout (or unrelated) are returned unchanged.
    Only rewrites when the legacy prefix is present; does not invent paths.
    """
    text = normalize_relpath_text(path_value)
    # Already under the new roots — do not rewrite inner segments (e.g. ``runs/``).
    if text.startswith("data/output/runs/") or text.startswith("data/output/marked_runs/"):
        return Path(text)
    if text.startswith("data/input/") or text.startswith("fixtures/"):
        return Path(text)

    for old, new in _LEGACY_DIR_REWRITES:
        if text == old or text.startswith(old + "/"):
            return Path(new + text[len(old) :])

    for old, new in _LEGACY_PREFIX_REWRITES:
        if text.startswith(old):
            return Path(new + text[len(old) :])
    return Path(text)


def legacy_relpath_candidates(path_value: str | Path) -> list[Path]:
    """Return unique candidate relative paths: as-given, then legacy rewrite if different."""
    original = Path(normalize_relpath_text(path_value))
    rewritten = rewrite_legacy_relpath(path_value)
    if rewritten == original:
        return [original]
    return [original, rewritten]


def resolve_project_path(path_value: str | Path, project_root: Path | None = None) -> Path:
    """Resolve a user path, rewriting known legacy prefixes when the original is missing.

    Prefers an existing path. Falls back to the rewritten layout under ``project_root``
    (or CWD) so CLI flags like ``--run-dir marked_runs/...`` keep working after the move.
    """
    path = Path(path_value)
    if path.exists():
        return path

    bases: list[Path] = []
    if project_root is not None:
        bases.append(project_root)
    bases.append(Path.cwd())

    seen: set[Path] = set()
    for base in bases:
        for rel in legacy_relpath_candidates(path):
            candidate = rel if rel.is_absolute() else base / rel
            try:
                key = candidate.resolve()
            except OSError:
                key = candidate
            if key in seen:
                continue
            seen.add(key)
            if candidate.exists():
                return candidate

    rewritten = rewrite_legacy_relpath(path)
    if rewritten != Path(normalize_relpath_text(path)):
        if project_root is not None and not rewritten.is_absolute():
            return project_root / rewritten
        return rewritten
    return path


#: How many suffixed names to try before giving up. A hundred runs of one family, at one
#: horizon, starting inside the same second would mean something is wrong with the caller
#: rather than with the clock, so the loop stops rather than spinning.
_MAX_RUN_DIR_ATTEMPTS: int = 100


def reserve_run_dir(out_dir: Path, run_name: str) -> str:
    """Create ``out_dir/run_name`` for this run alone, suffixing if it is taken.

    Returns the directory name actually reserved, which is ``run_name`` unless
    something already held it.

    **Why this exists.** A run directory is named
    ``metabonet_<family>_h<horizon>_<YYYYMMDD>_<HHMMSS>``, which resolves to one
    second, and every trainer used to open it with ``mkdir(exist_ok=True)``. Two
    runs of the same family at the same horizon that reach this line in the same
    second therefore got *the same directory*, and the second silently wrote its
    ``best_model.pt``, ``scalers.json`` and ``tuning_meta.json`` over the first.
    Nothing failed and nothing warned: the survivor looked like an ordinary run,
    and a leaderboard row pointing at that directory would carry another run's
    checkpoint as its provenance. That is the wrong-but-well-formed failure this
    repository keeps meeting -- the caller that first exposed it was a test
    launching two trainings back to back, which is also the cheapest way to hit
    it, but a wave that starts six jobs at once can hit it on the cluster, where
    the cost is a day of GPU rather than a red test.

    **Why it creates rather than checks.** ``mkdir`` without ``exist_ok`` is
    atomic on every filesystem we run on, so the directory is *claimed* by the
    process that wins the race. A check-then-create would leave exactly the gap
    it is meant to close, because two processes can both see the name free.

    The suffix is ``_2``, ``_3`` and so on, which both readers of these names
    already tolerate: ``metabonet.results._RUN_STAMP`` allows an underscore after
    the stamp, and ``scripts/recover_run_dirs.py`` searches rather than anchors.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, _MAX_RUN_DIR_ATTEMPTS + 1):
        candidate = run_name if attempt == 1 else f"{run_name}_{attempt}"
        try:
            (out_dir / candidate).mkdir()
        except FileExistsError:
            continue
        return candidate
    raise RuntimeError(
        f"Could not reserve a run directory under {out_dir}: "
        f"{run_name} and {_MAX_RUN_DIR_ATTEMPTS - 1} suffixed names are all taken."
    )
