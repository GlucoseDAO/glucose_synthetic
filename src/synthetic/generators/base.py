"""Interface shared by synthetic cohort generator backends."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import polars as pl

Config = Any


@dataclass(frozen=True)
class GeneratorBackend:
    """Operations needed by the model-agnostic synthetic pipeline."""

    name: str
    description: str
    load_config: Callable[[Path | None], Config]
    generate: Callable[..., dict[str, Any]]
    simulate_cohort: Callable[..., tuple[pl.DataFrame, list[dict[str, Any]]]]
    preload: Callable[[], None]
    perturb: Callable[[Config, np.random.Generator, float], tuple[Config, list[str]]]
