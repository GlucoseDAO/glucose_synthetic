"""CITRAS-FM zero-shot forecasting on the MetaboNet live board (T6).

CITRAS-FM (Hitachi, arXiv 2606.10798) is a 7.2 M-parameter covariate-informed
foundation model. Two properties earned it a place here: its native single-pass
horizon is 24 steps, matching this sprint's 24-step decision exactly, and it
accepts past-only observed covariates, so basal/bolus/carbs can reach the
glucose forecast without a fine-tune.

The upstream distribution provides the module ``citras_fm``; this package is
``citras`` so the two never shadow one another. The dependency lives in its own
``citras`` group (``uv sync --group citras``); nothing here is imported at CLI
start-up.

``run_zeroshot`` is deliberately NOT re-exported. Registering this family with
``common.model_spec`` (so a fine-tuned run can be submitted) makes
``_ensure_builtins_registered`` import this package, and ``citras.zeroshot``
reaches ``common.fm.zeroshot`` -> ``metabonet`` -> ``common.evaluation``, which
calls that very registration at import time. Import it from
``citras.zeroshot``, which is where it lives.
"""
from __future__ import annotations

from citras.predictor import (
    CITRAS_CONTEXT_STEPS,
    CITRAS_MAX_CONTEXT,
    CITRAS_PRED_LEN,
    DEFAULT_CITRAS_MODEL,
    DEFAULT_CITRAS_REVISION,
    CitrasPredictor,
    download_citras_weights,
    load_citras_model,
)

__all__ = [
    "CITRAS_CONTEXT_STEPS",
    "CITRAS_MAX_CONTEXT",
    "CITRAS_PRED_LEN",
    "DEFAULT_CITRAS_MODEL",
    "DEFAULT_CITRAS_REVISION",
    "CitrasPredictor",
    "download_citras_weights",
    "load_citras_model",
]
