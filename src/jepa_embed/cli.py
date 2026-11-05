"""``glucose embed`` — compare real and synthetic windows in the JEPA embedding."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import numpy as np
import typer

from common.paths import DEFAULT_JEPA_288_ENCODER, DEFAULT_METABONET_TRAIN, resolve_project_path
from jepa_embed.compare import embed_windows, nearest_real, plot_sources, sample_glucose_windows
from jepa_embed.encoder import load_encoder

app = typer.Typer(
    name="embed",
    help="Embed glucose windows with the JEPA encoder and compare real with synthetic.",
    add_completion=False,
    pretty_exceptions_enable=False,
    no_args_is_help=True,
)


@app.command("compare")
def compare(
    real: Annotated[Path, typer.Option("--real", help="Real MetaboNet-shaped parquet.")] = DEFAULT_METABONET_TRAIN,
    synthetic: Annotated[Path, typer.Option("--synthetic", help="Synthetic parquet from the simglucose generator.") ] = Path("data/input/synthetic/cohort.parquet"),
    checkpoint: Annotated[Path, typer.Option("--checkpoint")] = DEFAULT_JEPA_288_ENCODER,
    out_dir: Annotated[Path, typer.Option("--out-dir")] = Path("data/output/embed_compare"),
    n_windows: Annotated[int, typer.Option("--windows", min=3)] = 200,
    seed: Annotated[int, typer.Option("--seed")] = 0,
) -> None:
    """Write a PCA scatter and the nearest-real match for each synthetic window."""
    real_path = resolve_project_path(real)
    synthetic_path = resolve_project_path(synthetic)
    checkpoint_path = resolve_project_path(checkpoint)
    out = resolve_project_path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    real_windows = sample_glucose_windows(real_path, n_windows=n_windows, seed=seed)
    synth_windows = sample_glucose_windows(synthetic_path, n_windows=n_windows, seed=seed + 1)
    encoder = load_encoder(checkpoint_path)
    real_emb = embed_windows(encoder, real_windows)
    synth_emb = embed_windows(encoder, synth_windows)
    index, distance = nearest_real(real_emb, synth_emb)
    figure = plot_sources(real_emb, synth_emb, out / "pca_real_vs_synthetic.png")
    summary = {
        "real": str(real_path),
        "synthetic": str(synthetic_path),
        "checkpoint": str(checkpoint_path),
        "windows": int(len(real_windows)),
        "median_cosine_distance": float(np.median(distance)),
        "mean_cosine_distance": float(distance.mean()),
        "figure": str(figure),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    np.savez(out / "nearest.npz", index=index, distance=distance)
    typer.echo(
        f"Wrote {figure.name}: median cosine distance {summary['median_cosine_distance']:.3f} "
        f"over {summary['windows']} windows"
    )
