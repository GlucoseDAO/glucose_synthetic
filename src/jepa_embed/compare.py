"""Place real and synthetic glucose windows in the JEPA embedding and compare them.

Two views, both already in the competition code:

* PCA of the pooled patch embeddings, the scatter in ``encoder_plots``.
* Cosine nearest neighbour, the same match the person-identification probe used:
  each synthetic window is paired with the real window whose embedding is closest.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import torch

from jepa_embed.encoder import JepaEncoder

WINDOW_STEPS = 288


def sample_glucose_windows(
    path: Path,
    *,
    n_windows: int,
    length: int = WINDOW_STEPS,
    seed: int = 0,
) -> np.ndarray:
    """Return ``(n_windows, length)`` finite glucose series from a MetaboNet-shaped parquet."""
    frame = pl.scan_parquet(path)
    names = frame.collect_schema().names()
    glucose_col = "CGM" if "CGM" in names else "glucose"
    id_col = "id" if "id" in names else "User ID"
    if glucose_col not in names or id_col not in names:
        raise ValueError(f"{path} needs a glucose column and an id column, got {names}")
    columns = [id_col, glucose_col]
    time_col = "date" if "date" in names else None
    if time_col is not None:
        columns.append(time_col)
    ids = frame.select(pl.col(id_col).unique()).collect().get_column(id_col).to_list()
    if not ids:
        raise ValueError(f"{path} has no subjects")
    rng = np.random.default_rng(seed)
    take = min(len(ids), max(12, n_windows // 2))
    chosen = rng.choice(np.asarray(ids, dtype=object), size=take, replace=False).tolist()
    part = frame.filter(pl.col(id_col).is_in(chosen)).select(columns).collect()
    if time_col is not None:
        part = part.sort(time_col)
    windows: list[np.ndarray] = []
    for person in part.partition_by(id_col, maintain_order=True):
        values = person.get_column(glucose_col).cast(pl.Float64).to_numpy()
        if len(values) < length:
            continue
        for start in range(0, len(values) - length + 1, length):
            window = values[start : start + length]
            if np.isfinite(window).all() and np.min(window) > 0:
                windows.append(window.astype(np.float32))
            if len(windows) >= n_windows:
                break
        if len(windows) >= n_windows:
            break
    if len(windows) < 3:
        raise ValueError(f"{path} yielded {len(windows)} complete {length}-step windows")
    return np.stack(windows[:n_windows])


@torch.no_grad()
def embed_windows(encoder: JepaEncoder, windows: np.ndarray, *, batch_size: int = 64) -> np.ndarray:
    """Mean-pool patch tokens to one vector per window."""
    device = next(encoder.parameters()).device
    pieces: list[np.ndarray] = []
    for start in range(0, len(windows), batch_size):
        batch = torch.from_numpy(windows[start : start + batch_size]).to(device)
        tokens = encoder(batch)
        pieces.append(tokens.mean(dim=1).float().cpu().numpy())
    return np.concatenate(pieces)


def nearest_real(real: np.ndarray, synthetic: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Index and cosine distance of the nearest real embedding for each synthetic row.

    Same normalisation as the person-identification probe: unit vectors, then a
    dot product. Distance is ``1 - cosine``.
    """
    real_norm = real / np.maximum(np.linalg.norm(real, axis=1, keepdims=True), 1e-8)
    synth_norm = synthetic / np.maximum(np.linalg.norm(synthetic, axis=1, keepdims=True), 1e-8)
    cosine = synth_norm @ real_norm.T
    index = np.argmax(cosine, axis=1)
    distance = 1.0 - cosine[np.arange(len(synthetic)), index]
    return index.astype(np.int64), distance.astype(np.float64)


def plot_sources(real: np.ndarray, synthetic: np.ndarray, out_path: Path) -> Path:
    """PCA scatter of pooled embeddings, one colour per source."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA

    stacked = np.concatenate([real, synthetic])
    projected = PCA(n_components=2).fit_transform(stacked)
    n_real = len(real)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(projected[:n_real, 0], projected[:n_real, 1], s=12, alpha=0.7, label="real", c="#4C72B0")
    ax.scatter(projected[n_real:, 0], projected[n_real:, 1], s=12, alpha=0.7, label="synthetic", c="#C44E52")
    ax.set_title("JEPA embeddings of glucose windows")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path
