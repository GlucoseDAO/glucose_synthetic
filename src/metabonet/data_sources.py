"""Which data an arm trains on, is split by and is evaluated on, and whether that is the default.

Anton asked for this on 2026-09-24 after W31.1 trained on MetaboNet plus iLet with nothing in
``QUEUE.md`` or ``DASHBOARD.md`` saying so: its recipe overrode ``TRAIN_PARQUET`` and
``MANIFEST``, and every view printed the literal words ``train.parquet`` and ``manifest_v1``
whatever the recipe said. Added datasets belong to a separate experiment that has to be
instructed, so a non-default corpus, split or evaluation set is rendered as a warning, never as
a quiet value.

The defaults are read from ``slurm/env.sh``, the file every job sources, so the answer here
cannot drift from what a job would actually get. A recipe reaches a different file in two ways:
by setting one of the three variables, or by passing a flag (``--train``, ``--manifest``,
``--test``, ``--template``, ``--targets``) in ``EXTRA`` or ``SUBMIT_EXTRA``. Both are read.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path

#: The three roles, in the order a reader asks about them.
ROLES: tuple[str, ...] = ("train", "split", "eval")

#: The env.sh variable behind each role.
ROLE_VARIABLE: dict[str, str] = {"train": "TRAIN_PARQUET", "split": "MANIFEST", "eval": "TEST_PARQUET"}

#: The flags that override each role on a command line. ``--template`` and ``--targets`` have
#: no env.sh default: the live toolkit files are the submit command's own default, so naming
#: either one at all means the evaluation is on something else.
ROLE_FLAGS: dict[str, tuple[str, ...]] = {
    "train": ("--train",),
    "split": ("--manifest",),
    "eval": ("--test", "--template", "--targets"),
}

_ENV_LINE = re.compile(r'^\s*export\s+([A-Z_]+)="\$\{\1:-([^}]*)\}"')


@dataclass(frozen=True)
class DataSource:
    """One role's answer. ``default`` is Kleene: ``None`` means the source did not say."""

    role: str
    path: str
    default: bool | None
    words: str

    @property
    def warning(self) -> bool:
        return self.default is False


def repo_relative(value: str, repo: Path) -> str:
    """``$REPO/data/x`` or ``/abs/repo/data/x`` -> ``data/x``; anything else unchanged."""
    text = value.strip().strip("\"'")
    for prefix in ("$REPO/", "${REPO}/", f"{repo.resolve()}/", f"{repo}/"):
        if text.startswith(prefix):
            return text[len(prefix):]
    return text


@cache
def env_defaults(repo: Path) -> dict[str, str]:
    """The three defaults ``slurm/env.sh`` gives, repo-relative. Refuses rather than guesses.

    A rename in env.sh that this parser stopped seeing would make every arm read as
    non-default, or, with a guessed fallback, every arm read as default. Neither is allowed to
    happen quietly, so a missing default is an error naming the file.
    """
    env = repo / "slurm" / "env.sh"
    found: dict[str, str] = {}
    for line in env.read_text().splitlines():
        m = _ENV_LINE.match(line)
        if m and m.group(1) in ROLE_VARIABLE.values():
            found[m.group(1)] = repo_relative(m.group(2), repo)
    missing = sorted(set(ROLE_VARIABLE.values()) - set(found))
    if missing:
        raise ValueError(f"{env} no longer sets a default for {', '.join(missing)}; "
                         "metabonet.data_sources reads the defaults from there")
    return found


def _resolve(path: str, repo: Path) -> Path:
    """Where a recipe-relative path lives on this machine, for reading a manifest's hash."""
    text = path.replace("${SCRATCH_ROOT}", "$SCRATCH_ROOT").replace("$SCRATCH_ROOT", str(repo.parent))
    p = Path(text)
    return p if p.is_absolute() else repo / p


def manifest_hash(path: str, repo: Path) -> str:
    """The first eight characters of a manifest's ``content_hash``, or ``""`` if unreadable here."""
    try:
        data = json.loads(_resolve(path, repo).read_text())
    except (OSError, ValueError):
        return ""
    return str(data.get("content_hash") or "")[:8] if isinstance(data, dict) else ""


def _flag_value(text: str, flag: str) -> str:
    m = re.search(rf"(?<![\w-]){re.escape(flag)}(?:=|\s+)(?!-)(\S+)", text)
    return m.group(1).strip("\"'") if m else ""


def _describe(role: str, path: str, is_default: bool | None, repo: Path, via: str = "") -> DataSource:
    name = Path(path).name if path else ""
    if role == "train":
        words = ("MetaboNet train (default)" if is_default
                 else f"**NOT MetaboNet: `{name}`**{via}")
    elif role == "split":
        h = manifest_hash(path, repo)
        stem = Path(name).stem.replace("manifest_", "manifest ") if name else ""
        words = (f"{stem or 'manifest v1'} {h}".strip() if is_default
                 else f"**NOT manifest_v1: `{name}` {h or '(hash not readable here)'}**{via}")
    else:
        words = ("live test set (default)" if is_default
                 else f"**NOT the live test set: `{name}`**{via}")
    return DataSource(role=role, path=path, default=is_default, words=words)


def recipe_sources(cfg: dict[str, str], repo: Path) -> dict[str, DataSource]:
    """What a recipe's job would read for each role. An unset variable is the default: env.sh
    applies it, which is a fact about the job and not a gap in the recipe."""
    defaults = env_defaults(repo)
    flags = " ".join((cfg.get("EXTRA", ""), cfg.get("SUBMIT_EXTRA", "")))
    out: dict[str, DataSource] = {}
    for role in ROLES:
        var = ROLE_VARIABLE[role]
        default = defaults[var]
        # Every override of this role, so a recipe that changes the test file AND passes a
        # template shows both, not whichever was checked first.
        others: list[tuple[str, str]] = []
        value = repo_relative(cfg.get(var, ""), repo)
        if value and value != default:
            others.append((value, f"`{var}` in the recipe"))
        for flag in ROLE_FLAGS[role]:
            given = repo_relative(_flag_value(flags, flag), repo)
            if given and (flag in ("--template", "--targets") or given != default):
                others.append((given, f"`{flag}`"))
        if not others:
            out[role] = _describe(role, default, True, repo)
            continue
        parts = [_describe(role, path, False, repo, f" (from {via})") for path, via in others]
        out[role] = DataSource(role=role, path=parts[0].path, default=False,
                               words="; ".join(x.words for x in parts))
    return out


def screen_source(meta: dict[str, str], repo: Path) -> DataSource | None:
    """What a run that read a prepared screen cache trained on, from the cache's own record.

    A screen run never opens the training parquet: it reads the window bank that
    `metabonet.covariate_screen` wrote, so it records `screen_dir` and no `train_parquet`, and
    its cell said "not recorded" although the answer was on disk (tooling notes, open item). The
    cache's `screen.json` records the size of the parquet it was built from, not its path, so
    this compares that size with the default training parquet's -- the same size-not-hash
    evidence `train_parquet_bytes` uses -- and says which comparison it made. None when the run
    read no cache.
    """
    raw = str(meta.get("screen_dir") or "").strip()
    if not raw:
        return None
    rel = repo_relative(raw, repo)
    where = (repo / rel) if not Path(rel).is_absolute() else Path(rel)
    shown = f"the screen cache `{Path(rel).name}`"
    info_path = where / "screen.json"
    if not info_path.is_file():
        return DataSource("train", rel, None, f"{shown}, whose screen.json is not readable here")
    config = json.loads(info_path.read_text()).get("config", {})
    size = config.get("source_size")
    default = repo / env_defaults(repo)["TRAIN_PARQUET"]
    if not size or not default.is_file():
        return DataSource("train", rel, None, f"{shown}; what it was built from is not recorded")
    if int(size) == default.stat().st_size:
        return DataSource("train", rel, True,
                          f"MetaboNet train (default), through {shown}, built from a file of its size")
    return DataSource("train", rel, False,
                      f"**NOT the default training parquet: {shown} was built from a "
                      f"{int(size):,}-byte file, and the default is {default.stat().st_size:,} bytes**")


def run_sources(meta: dict[str, str], repo: Path, recipe: dict[str, DataSource] | None = None
                ) -> dict[str, DataSource]:
    """What a run's own configuration says it trained on and was split by.

    ``train_parquet`` has been written by the trainers since 2026-09-25; a run from before that
    does not say, and its cell says so and names what the recipe gives, rather than printing
    the default as though the run had recorded it. The split is compared by hash, because
    ``manifest_hash`` has been recorded far longer than any path.
    """
    defaults = env_defaults(repo)
    out: dict[str, DataSource] = {}
    train = repo_relative(meta.get("train_parquet", ""), repo)
    cache_src = screen_source(meta, repo)
    if train:
        out["train"] = _describe("train", train, train == defaults["TRAIN_PARQUET"], repo)
    elif cache_src is not None:
        out["train"] = cache_src
    else:
        told = f"; the recipe gives {recipe['train'].words}" if recipe else ""
        out["train"] = DataSource("train", "", None,
                                  f"not recorded in the run's own configuration{told}")
    got = str(meta.get("manifest_hash") or "").strip()[:8]
    want = manifest_hash(defaults["MANIFEST"], repo)
    path = repo_relative(meta.get("manifest_path", ""), repo)
    if got:
        is_default = got == want if want else None
        shown = path or (recipe["split"].path if recipe else "")
        src = _describe("split", shown or defaults["MANIFEST"], is_default, repo)
        if is_default is False:
            what = f"`{Path(shown).name}` {got}" if shown else f"the manifest with hash {got}"
            src = DataSource("split", shown, False, f"**NOT manifest_v1: {what}**")
        out["split"] = src
    else:
        told = f"; the recipe gives {recipe['split'].words}" if recipe else ""
        out["split"] = DataSource("split", "", None, f"no manifest recorded by the run{told}")
    return out


def warnings(sources: dict[str, DataSource]) -> list[str]:
    """The warning words among ``sources``, in role order."""
    return [sources[r].words for r in ROLES if r in sources and sources[r].warning]
