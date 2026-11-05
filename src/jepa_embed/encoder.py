"""Glucose-only JEPA encoder.

This is the encoder from the competition's SugarJepa pretraining, kept so a
window of real glucose and a window of simulated glucose can be placed in the
same space. It does not forecast, and it does not read future covariates.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class JepaBlock(nn.Module):
    """Pre-norm transformer block used by :class:`JepaEncoder`."""

    def __init__(self, dim: int, n_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.attn(h, h, h, key_padding_mask=padding_mask, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))


class JepaEncoder(nn.Module):
    """Glucose series to patch embeddings.

    ``glucose`` is ``(batch, n_time_steps)``. The output is
    ``(batch, n_patches, embed_dim)``. Normalisation is a per-window z-score,
    so absolute level is removed and shape is what the embedding keeps.
    """

    def __init__(
        self,
        n_time_steps: int,
        patch_size: int = 8,
        embed_dim: int = 96,
        n_layers: int = 3,
        n_heads: int = 6,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        norm: str = "instance",
    ):
        super().__init__()
        if n_time_steps % patch_size != 0:
            raise ValueError(
                f"n_time_steps ({n_time_steps}) must be divisible by patch_size ({patch_size})"
            )
        if norm not in ("instance", "none"):
            raise ValueError(f"norm must be 'instance' or 'none', got {norm!r}")
        self.n_time_steps = n_time_steps
        self.n_patches = n_time_steps // patch_size
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.norm_mode = norm
        self.patch_embed = nn.Conv1d(1, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.pos_enc = PositionalEncoding(embed_dim, max_len=self.n_patches)
        self.blocks = nn.ModuleList(
            [JepaBlock(embed_dim, n_heads, mlp_ratio, dropout) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, glucose: torch.Tensor) -> torch.Tensor:
        if self.norm_mode == "instance":
            mean = glucose.mean(dim=1, keepdim=True)
            std = glucose.std(dim=1, keepdim=True).clamp_min(1e-6)
            glucose = (glucose - mean) / std
        x = self.patch_embed(glucose.unsqueeze(1)).transpose(1, 2)
        x = self.pos_enc(x)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


def load_encoder(checkpoint: Path, *, device: str = "cpu") -> JepaEncoder:
    """Load ``encoder_best.pt`` beside its ``config.json``."""
    checkpoint = Path(checkpoint)
    config_path = checkpoint.with_name("config.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    encoder = JepaEncoder(
        n_time_steps=int(config["n_time_steps"]),
        patch_size=int(config["patch_size"]),
        embed_dim=int(config["embed_dim"]),
        n_layers=int(config["n_layers"]),
        n_heads=int(config["n_heads"]),
        norm=str(config.get("norm", "instance")),
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    encoder.load_state_dict(state, strict=True)
    return encoder.to(device).eval()
