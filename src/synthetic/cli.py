"""``glucose synthetic`` — build a cohort and score it against real people."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated

import typer

from common.paths import resolve_project_path
from synthetic.generators.registry import DEFAULT_GENERATOR, available_generators
from synthetic.ops import (
    DEFAULT_MANIFEST,
    DEFAULT_REAL_PEOPLE,
    DEFAULT_SEED,
    DEFAULT_TRAIN,
    DEFAULT_WORKERS,
    default_results_dir,
    features,
    generate_cohort,
    lowdata_manifest,
    realism,
    report,
    tune,
)

app = typer.Typer(
    name="synthetic",
    help="Simulate a glucose cohort and compare it with real people.",
    add_completion=False,
    pretty_exceptions_enable=False,
    no_args_is_help=True,
)

_TAG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def _tag(value: str) -> str:
    if not _TAG.fullmatch(value):
        raise typer.BadParameter("use letters, digits, '_', '.' or '-'")
    return value


def _existing(path: Path) -> Path:
    resolved = resolve_project_path(path)
    if not resolved.is_file():
        typer.echo(f"error: file not found: {resolved}", err=True)
        raise typer.Exit(1)
    return resolved


def _generator(value: str) -> str:
    if value not in available_generators():
        raise typer.BadParameter(f"choose one of: {', '.join(available_generators())}")
    return value


def _split_arms(arms: list[str]) -> list[str]:
    return [piece for item in arms for piece in item.split(",") if piece]


@app.command("generate")
def generate_cmd(
    out: Annotated[Path, typer.Option("--out", help="Parquet to write.")],
    people: Annotated[int, typer.Option("--people", min=1, help="How many people to simulate.")],
    days: Annotated[int, typer.Option("--days", min=1, help="Days each person lives.")] = 10,
    seed: Annotated[int, typer.Option("--seed")] = DEFAULT_SEED,
    workers: Annotated[int, typer.Option("--workers", min=1, help="Simulation processes. The default leaves two cores free.")] = DEFAULT_WORKERS,
    config: Annotated[Path | None, typer.Option("--config", help="Tuning JSON. Omit for the generator defaults.")] = None,
    generator: Annotated[str, typer.Option("--generator", callback=_generator, help="Synthetic body backend.")] = DEFAULT_GENERATOR,
) -> None:
    """Simulate people with a selected backend and write a canonical cohort parquet."""
    if config is not None:
        config = _existing(config)
    raise typer.Exit(generate_cohort(
        out, people=people, days=days, seed=seed, workers=workers, config=config, generator=generator,
    ))


@app.command("realism")
def realism_cmd(
    synthetic: Annotated[Path, typer.Option("--synthetic", help="Synthetic cohort parquet.")],
    tag: Annotated[str, typer.Option("--tag", help="Name used in REALISM_<tag>.md.", callback=_tag)],
    train: Annotated[Path, typer.Option("--train", help="Real MetaboNet parquet.")] = DEFAULT_TRAIN,
    manifest: Annotated[Path, typer.Option("--manifest", help="Subject manifest. Real people are the fit role.")] = Path(DEFAULT_MANIFEST),
    real_people: Annotated[int, typer.Option("--real-people", min=1, help="Fit people drawn as the real reference.")] = DEFAULT_REAL_PEOPLE,
    seed: Annotated[int, typer.Option("--seed")] = DEFAULT_SEED,
    out_dir: Annotated[Path, typer.Option("--out-dir", help="Where REALISM_<tag>.md and .json are written.")] = default_results_dir(),
) -> None:
    """Compare a synthetic cohort with real people and write the realism gate.

    Exits 0 when every gate metric's synthetic median is inside the real 10th–90th band, and 3 when it is not.
    """
    raise typer.Exit(realism(
        synthetic=_existing(synthetic),
        tag=tag,
        train=_existing(train),
        manifest=_existing(manifest),
        real_people=real_people,
        seed=seed,
        out_dir=out_dir,
    ))


@app.command("tune")
def tune_cmd(
    tag: Annotated[str, typer.Option("--tag", callback=_tag)],
    config: Annotated[Path | None, typer.Option("--config", help="Tuning JSON to start from.")] = None,
    trials: Annotated[int, typer.Option("--trials", min=1)] = 12,
    people: Annotated[int, typer.Option("--people", min=1)] = 40,
    days: Annotated[int, typer.Option("--days", min=1)] = 6,
    workers: Annotated[int, typer.Option("--workers", min=1, help="Simulation processes. The default leaves two cores free.")] = DEFAULT_WORKERS,
    train: Annotated[Path, typer.Option("--train")] = DEFAULT_TRAIN,
    manifest: Annotated[Path, typer.Option("--manifest")] = Path(DEFAULT_MANIFEST),
    real_people: Annotated[int, typer.Option("--real-people", min=1)] = DEFAULT_REAL_PEOPLE,
    seed: Annotated[int, typer.Option("--seed")] = DEFAULT_SEED,
    out_dir: Annotated[Path, typer.Option("--out-dir")] = default_results_dir(),
    generator: Annotated[str, typer.Option("--generator", callback=_generator, help="Synthetic body backend.")] = DEFAULT_GENERATOR,
) -> None:
    """Hill-climb backend-declared generator knobs against real people."""
    if config is not None:
        config = _existing(config)
    raise typer.Exit(tune(
        tag=tag,
        config=config,
        trials=trials,
        people=people,
        days=days,
        workers=workers,
        train=_existing(train),
        manifest=_existing(manifest),
        real_people=real_people,
        seed=seed,
        out_dir=out_dir,
        generator=generator,
    ))


@app.command("features")
def features_cmd(
    tag: Annotated[str, typer.Option("--tag", callback=_tag)],
    train: Annotated[Path, typer.Option("--train")] = DEFAULT_TRAIN,
    manifest: Annotated[Path, typer.Option("--manifest")] = Path(DEFAULT_MANIFEST),
    fit_people: Annotated[int, typer.Option("--fit-people", min=1)] = 120,
    new_people: Annotated[int, typer.Option("--new-people", min=1)] = 80,
    stride: Annotated[int, typer.Option("--stride", min=1, help="Forecast origins every this many steps.")] = 24,
    trees: Annotated[int, typer.Option("--trees", min=1)] = 400,
    threads: Annotated[int, typer.Option("--threads", min=1)] = 4,
    seed: Annotated[int, typer.Option("--seed")] = DEFAULT_SEED,
    out_dir: Annotated[Path, typer.Option("--out-dir")] = default_results_dir(),
) -> None:
    """Fit trees on raw history and on raw history plus the physiology channels."""
    raise typer.Exit(features(
        tag=tag,
        train=_existing(train),
        manifest=_existing(manifest),
        fit_people=fit_people,
        new_people=new_people,
        stride=stride,
        trees=trees,
        threads=threads,
        seed=seed,
        out_dir=out_dir,
    ))


@app.command("lowdata-manifest")
def lowdata_cmd(
    fraction: Annotated[float, typer.Option("--fraction", help="Share of fit people to keep, in (0, 1].")],
    out: Annotated[Path, typer.Option("--out", help="Manifest JSON to write.")],
    manifest: Annotated[Path, typer.Option("--manifest")] = Path(DEFAULT_MANIFEST),
    seed: Annotated[int, typer.Option("--seed")] = 1,
) -> None:
    """Copy the manifest keeping only a fraction of the fit people.

    Tuning and confirmation people stay, so a run on the copy validates on the same new people.
    """
    if not 0.0 < fraction <= 1.0:
        raise typer.BadParameter("fraction must be in (0, 1]")
    raise typer.Exit(lowdata_manifest(
        manifest=_existing(manifest),
        fraction=fraction,
        seed=seed,
        out=out,
    ))


@app.command("report")
def report_cmd(
    tag: Annotated[str, typer.Option("--tag", callback=_tag)],
    runs: Annotated[Path, typer.Option("--runs", help="Directory of training runs.")] = Path("data/output/runs/w41"),
    arms: Annotated[
        list[str],
        typer.Option("--arms", help="Arm name, or name:baseline. Repeat the flag or separate names with commas."),
    ] = ["A", "B1"],
    baseline: Annotated[str, typer.Option("--baseline", help="Control arm when an entry has no :baseline.")] = "A",
    out_dir: Annotated[Path, typer.Option("--out-dir")] = default_results_dir(),
) -> None:
    """Table validation MARD from each arm's epoch_metrics.csv."""
    parsed = _split_arms(arms)
    if not parsed:
        raise typer.BadParameter("pass at least one arm")
    raise typer.Exit(report(tag=tag, runs=runs, arms=parsed, baseline=baseline, out_dir=out_dir))
