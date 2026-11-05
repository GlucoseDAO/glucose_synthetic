"""Nearest-real matching of embeddings."""
from __future__ import annotations

import numpy as np

from jepa_embed.compare import nearest_real


def test_nearest_real_matches_a_copy() -> None:
    real = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    synthetic = np.array([[0.0, 2.0], [3.0, 0.0]], dtype=np.float64)
    index, distance = nearest_real(real, synthetic)
    assert index.tolist() == [1, 0]
    assert np.allclose(distance, 0.0)
