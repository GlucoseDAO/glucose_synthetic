#!/usr/bin/env python3
"""Model-family descriptors: features, CSV columns, build, scaler extract.

``common`` holds only the Protocol / registry. Each model package
implements a concrete spec (e.g. ``sugar_one/sugar_one_spec.py``).
Architecture modules (``*_model.py``) stay torch-only for checkpoint reuse.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

import torch
import torch.nn as nn

from common.scalers import ScalerLike

_FAMILY_SPECS: dict[str, ModelFamilySpec] = {}

# Lazy import paths so registering all families does not require every optional
# dependency (e.g. JEPA weights) at import time of unrelated CLIs.
_FAMILY_LAZY_IMPORTS: dict[str, str] = {
    "sugar_one": "sugar_one.sugar_one_spec:SUGAR_ONE_SPEC",
    "nf": "nf_baselines.nf_spec:NF_SPEC",
    "naive": "naive_baselines.naive_spec:NAIVE_SPEC",
    "gbm": "gbm_baselines.gbm_spec:GBM_SPEC",
    "conv_transformer": "conv_transformer.spec:CONV_TRANSFORMER_SPEC",
    "citras": "citras.citras_spec:CITRAS_SPEC",
}


@runtime_checkable
class ModelFamilySpec(Protocol):
    """Per-model metadata for training, eval, and scaler persistence."""

    kind: str
    feature_names: Sequence[str]
    n_features: int
    value_columns: Mapping[str, str]
    csv_column_aliases: Mapping[str, Sequence[str]]
    covariate_aliases: Mapping[str, Sequence[str]]
    fingerprint_keys: Sequence[str]
    # Keys that must be ABSENT — what tells a family apart from one that extends
    # it and therefore carries every one of its fingerprint keys too.
    exclude_keys: Sequence[str]
    ffill_bfill_columns: Sequence[str]
    zero_fill_columns: Sequence[str]

    def build_model(self, meta: Mapping[str, Any], device: torch.device) -> nn.Module:
        """Construct an untrained model from run metadata."""

    def extract_scalers(self, dataset: Any) -> dict[str, ScalerLike]:
        """Pull fitted scalers off a window dataset for this family."""

    def build_window_dataset(
        self,
        df: Any,
        *,
        input_steps: int,
        horizon: int,
        scalers: Mapping[str, ScalerLike] | None = None,
        fit_scalers: bool = False,
        window_stride: int = 1,
        meta: Mapping[str, Any] | None = None,
    ) -> Any:
        """Build a sliding-window dataset for this family."""

    def infer_batch(
        self,
        model: nn.Module,
        batch: Any,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one eval batch; return ``(y_true, y_pred)`` on ``device``."""


def split_batch(
    batch: Any, device: torch.device | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """``(x, y, known_future)`` from a two- or three-element batch.

    A window dataset yields ``(x, y)`` unless the arm named announced-future
    channels, in which case it yields a third ``(B, H, C)`` tensor as well (see
    :class:`common.data.multichannel.MultichannelWindowDataset`). Every training
    and evaluation loop goes through this helper so the past-only path stays
    exactly one tuple unpack and no loop has to know which kind it is holding.
    """
    if len(batch) == 3:
        x, y, known = batch
    else:
        x, y = batch
        known = None
    if device is not None:
        x = x.to(device)
        y = y.to(device)
        if known is not None:
            known = known.to(device)
    return x, y, known


def announced_future_names(
    meta: Mapping[str, Any] | None, feature_names: Sequence[str]
) -> tuple[str, ...]:
    """The covariate channels a run declared as announced over the horizon.

    Read from the run's own metadata rather than from a flag, so a checkpoint is
    always rebuilt and scored through the interface it was fitted with.
    ``"none"`` and the empty string both mean past-only, which is what every row
    recorded before wave 22 was. The CLI passes a comma-separated string and a
    reloaded ``tuning_meta.json`` may hold either that or a list, so both are
    accepted here rather than in each family that reads the declaration.

    Lives in ``common`` because three families now parse the same cell -- the
    ConvTransformer, the NeuralForecast wrapper and, through its own channel-index
    variant, CITRAS-FM -- and a recipe that says ``carbs`` and a leaderboard row
    that declares ``carbs`` must never mean two different columns.
    """
    raw = (meta or {}).get("future_channels", ())
    names = raw.split(",") if isinstance(raw, str) else list(raw)
    names = tuple(str(n).strip() for n in names if str(n).strip())
    names = tuple(n for n in names if n.lower() != "none")
    unknown = [n for n in names if n not in tuple(feature_names)]
    if unknown:
        raise ValueError(
            f"future_channels {unknown} are not channels of this family's window "
            f"{list(feature_names)}"
        )
    return names


def forward_with_future(
    model: nn.Module, x: torch.Tensor, known: torch.Tensor | None
) -> torch.Tensor:
    """``model(x)``, or ``model(x, known)`` when an announced-future block exists.

    Calling ``model(x)`` with one argument whenever there is nothing announced is
    what keeps every past-only family working untouched: a model that never grew
    a second parameter is never handed one.
    """
    return model(x) if known is None else model(x, known)


def infer_batch_xy(
    model: nn.Module,
    batch: Any,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Default batch unpack + forward, past-only or with an announced future."""
    x, y, known = split_batch(batch, device)
    return y, forward_with_future(model, x, known)


def register_family_spec(spec: ModelFamilySpec) -> None:
    """Register or replace a model-family spec."""
    key = _normalize_kind(spec.kind)
    _FAMILY_SPECS[key] = spec


def list_family_kinds() -> list[str]:
    """Return registered kinds (loads built-in lazy entries first)."""
    _ensure_builtins_registered()
    return sorted(_FAMILY_SPECS)


def get_family_spec(kind: str) -> ModelFamilySpec:
    """Resolve a family spec by kind string."""
    key = _normalize_kind(kind)
    _ensure_builtins_registered(key)
    if key not in _FAMILY_SPECS:
        # aliases
        aliases = {
            "sugarone": "sugar_one",
            "sugar_jepa": "sugar_jepa2",
            "sugarjepa": "sugar_jepa2",
            "sugarjepa2": "sugar_jepa2",
        }
        key = aliases.get(key, key)
        _ensure_builtins_registered(key)
    if key not in _FAMILY_SPECS:
        known = ", ".join(list_family_kinds())
        raise ValueError(f"Unknown model family {kind!r}. Known: {known}")
    return _FAMILY_SPECS[key]


def detect_family_kind(
    meta: Mapping[str, Any],
    state: Mapping[str, Any] | None = None,
) -> str:
    """Detect family kind from metadata and/or checkpoint state_dict keys.

    Fingerprinting requires *every* key of a family's fingerprint and none of
    its ``exclude_keys``. Matching on any one key would misread a family that
    extends another: a real ``sugar_jepa2`` checkpoint carries SugarOne's three
    covariate embeddings alongside its own encoder, so ``any()`` would call it
    ``sugar_one`` and the load would then fail under ``strict=True``.
    """
    _ensure_builtins_registered()
    explicit = meta.get("model_type") or meta.get("model") or meta.get("kind")
    if explicit is not None:
        norm = _normalize_kind(str(explicit))
        aliases = {
            "sugarone": "sugar_one",
            "sugar_jepa": "sugar_jepa2",
            "sugarjepa": "sugar_jepa2",
            "sugarjepa2": "sugar_jepa2",
        }
        norm = aliases.get(norm, norm)
        if norm in _FAMILY_SPECS or norm in _FAMILY_LAZY_IMPORTS:
            return norm

    if state is not None:
        normalized_keys = {str(k).removeprefix("_orig_mod.") for k in state}
        for kind in list_family_kinds():
            spec = get_family_spec(kind)
            # An empty fingerprint identifies nothing; `all()` over it matches
            # every checkpoint, so such a family is never detectable by keys.
            if not spec.fingerprint_keys:
                continue
            if not all(fk in normalized_keys for fk in spec.fingerprint_keys):
                continue
            if any(ek in normalized_keys for ek in spec.exclude_keys):
                continue
            return kind

    raise ValueError(
        "Could not detect model family from metadata/checkpoint. "
        "Pass an explicit model type."
    )


def arch_hparams_from_meta(meta: Mapping[str, Any]) -> dict[str, Any]:
    """Shared architecture hyperparameter extraction from run metadata."""
    return {
        "input_steps": int(meta.get("input_steps", 128)),
        "d_model": int(meta.get("d_model", 32)),
        "n_heads": int(meta.get("n_heads", 8)),
        "ff_units": int(meta.get("ff_units", 128)),
        "n_blocks": int(meta.get("n_blocks", 5)),
        "horizon": int(meta.get("horizon", 12)),
        "dropout": float(meta.get("dropout", 0.1)),
    }


def _normalize_kind(kind: str) -> str:
    return kind.strip().lower().replace("-", "_")


def _ensure_builtins_registered(kind: str | None = None) -> None:
    targets = [kind] if kind else list(_FAMILY_LAZY_IMPORTS)
    for key in targets:
        if key is None:
            continue
        if key in _FAMILY_SPECS:
            continue
        path = _FAMILY_LAZY_IMPORTS.get(key)
        if path is None:
            continue
        module_path, attr = path.split(":")
        module = __import__(module_path, fromlist=[attr])
        spec = getattr(module, attr)
        register_family_spec(spec)
