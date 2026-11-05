"""Closed-form forecast floors under the repo's own window/scaler contract."""

from naive_baselines.naive_model import (
    NAIVE_METHODS,
    METHOD_DAMPED_TREND,
    METHOD_LINEAR_TREND,
    METHOD_PERSISTENCE,
    NaiveWindowModel,
    normalize_method,
)

__all__ = [
    "NAIVE_METHODS",
    "METHOD_DAMPED_TREND",
    "METHOD_LINEAR_TREND",
    "METHOD_PERSISTENCE",
    "NaiveWindowModel",
    "normalize_method",
]
