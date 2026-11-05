"""Which validation metric gates the saved checkpoint, and which way it points.

A leaf module on purpose: two unrelated training loops (``sugar_one`` and
``glucofm``) select checkpoints, and a second copy of this vocabulary is how the
two would drift apart. It imports nothing from the project, so any family can
reach it without dragging a trainer in.

**Why the direction matters.** ``val_loss`` and ``val_mard_60min`` improve
downward, ``val_dts_a_60min`` upward. A loop that assumes "lower is better"
silently keeps the *worst* zone-A checkpoint, with no error and a plausible
number, so the direction lives with the name rather than beside it.
"""
from __future__ import annotations

MONITOR_DIRECTIONS: dict[str, str] = {
    "val_loss": "min",
    "val_mard_60min": "min",
    "val_dts_a_60min": "max",
    # C55 gap mode: the worse of the forward and gap-mode validation MARD, each normalised by
    # its first value (metabonet.forecast_contract.make_dual_val_metrics_fn).
    "selection_score": "min",
}
DEFAULT_MONITOR: str = "val_loss"


def monitor_improved(candidate: float, best: float, monitor: str) -> bool:
    """True when ``candidate`` beats ``best`` for this monitor's direction."""
    if MONITOR_DIRECTIONS[monitor] == "max":
        return candidate > best
    return candidate < best


def monitor_initial(monitor: str) -> float:
    """The starting 'best', so the first evaluated epoch always improves on it."""
    return float("-inf") if MONITOR_DIRECTIONS[monitor] == "max" else float("inf")
