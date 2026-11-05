"""Inspect, convert, and train on MetaboNet-shaped parquet."""
from __future__ import annotations

from pathlib import Path
from typing import Annotated, Optional

import polars as pl
import typer

from common.data.metabonet import (
    DEFAULT_HOLDOUT_FRACTION,
    DEFAULT_METABONET_PARQUET,
    convert_metabonet,
    is_metabonet_path,
    metabonet_columns,
)
from metabonet.train import train as train_competition
from common.paths import resolve_project_path

app = typer.Typer(
    name="metabonet",
    help="Inspect, convert, and train past-only models on MetaboNet-shaped parquet.",
    add_completion=False,
    pretty_exceptions_enable=False,
    no_args_is_help=True,
)
app.command("train")(train_competition)


def _resolve_input(path: Path | None) -> Path:
    resolved = resolve_project_path(path or DEFAULT_METABONET_PARQUET)
    if not resolved.is_file():
        typer.echo(f"Error: parquet not found: {resolved}", err=True)
        raise typer.Exit(1)
    if not is_metabonet_path(resolved):
        typer.echo(f"Error: {resolved} is not a MetaboNet parquet (need CGM, id, date).", err=True)
        raise typer.Exit(1)
    return resolved


@app.command("inspect")
def inspect(
    input_path: Annotated[
        Optional[Path],
        typer.Option("--input", help="MetaboNet parquet (default: data/input/metabonet/train.parquet)."),
    ] = None,
) -> None:
    """Print schema, sources, and row counts."""
    path = _resolve_input(input_path)
    frame = pl.scan_parquet(path)
    n_rows = frame.select(pl.len()).collect().item()
    n_ids = frame.select(pl.col("id").n_unique()).collect().item()
    typer.echo(f"File     : {path}")
    typer.echo(f"Rows     : {n_rows:,}")
    typer.echo(f"Subjects : {n_ids:,}")
    typer.echo("Columns  : " + ", ".join(metabonet_columns(path)))
    sources = (
        frame.group_by("source_file")
        .agg(pl.len().alias("rows"), pl.col("id").n_unique().alias("subjects"))
        .sort("rows", descending=True)
        .collect()
    )
    typer.echo("Sources:")
    for row in sources.iter_rows(named=True):
        typer.echo(f"  {row['source_file']}: {row['rows']:,} rows, {row['subjects']} subjects")


@app.command("convert")
def convert(
    input_path: Annotated[
        Optional[Path],
        typer.Option("--input", help="MetaboNet parquet (default: data/input/metabonet/train.parquet)."),
    ] = None,
    out: Annotated[
        Path,
        typer.Option("--out", help="Output .csv or .parquet."),
    ] = Path("data/input/metabonet/ready.parquet"),
    source: Annotated[
        list[str],
        typer.Option("--source", help="Keep only these source_file values (repeatable)."),
    ] = [],
    exclude_source: Annotated[
        list[str],
        typer.Option("--exclude-source", help="Drop these source_file values (repeatable)."),
    ] = [],
    max_subjects: Annotated[
        Optional[int],
        typer.Option("--max-subjects", help="Cap distinct users after ranking by covariate coverage."),
    ] = None,
    holdout: Annotated[
        float,
        typer.Option("--holdout", help="Last fraction of each user held out (0 disables)."),
    ] = DEFAULT_HOLDOUT_FRACTION,
    unique_id: Annotated[
        str,
        typer.Option("--unique-id", help="sequence_id (gap segments) or user_id."),
    ] = "sequence_id",
) -> None:
    """Write a training table with basal in U/h, composite ids, and a holdout split."""
    path = _resolve_input(input_path)
    holdout_fraction = None if holdout <= 0 else holdout
    table = convert_metabonet(
        path,
        out=out,
        sources=source or None,
        exclude_sources=exclude_source or None,
        max_subjects=max_subjects,
        holdout_fraction=holdout_fraction,
        unique_id_choice=unique_id,
    )
    n_users = table["User ID"].n_unique() if "User ID" in table.columns else 0
    typer.echo(f"Wrote {len(table):,} rows ({n_users} users) to {out}")
