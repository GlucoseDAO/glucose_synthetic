#!/usr/bin/env python3
"""Synthetic glucose generation and evaluation CLI."""
from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

import typer

from jepa_embed.cli import app as embed_app
from metabonet.cli import app as metabonet_app
from synthetic.cli import app as synthetic_app

app = typer.Typer(
    name="glucose",
    help=(
        "Generate and evaluate synthetic glucose cohorts. "
        "Build a cohort with `glucose synthetic generate`. "
        "Compare real and synthetic windows with `glucose embed compare`."
    ),
    add_completion=False,
    pretty_exceptions_enable=False,
    no_args_is_help=True,
)
app.add_typer(metabonet_app, name="metabonet")
app.add_typer(embed_app, name="embed")
app.add_typer(synthetic_app, name="synthetic")


def _package_version() -> str:
    try:
        return version("glucose-forecasting")
    except PackageNotFoundError:
        return "0.1.0"


@app.command("info")
def info() -> None:
    """Print the package version."""
    typer.echo(f"glucose-forecasting {_package_version()}")
