#!/usr/bin/env python3
"""ConvTransformer family spec: the SugarOne window contract, build from metadata, scalers.

The family reads the same ``(B, T, 4)`` scaled windows as SugarOne and KANMixer, so it runs
through the shared ``metabonet train`` loop and the shared ``submit`` path unchanged. What
is its own is the architecture, rebuilt from ``tuning_meta.json`` by :meth:`build_model`, so
a checkpoint carries every setting that makes an arm differ from its control: ``conv_stem``
(``multiscale`` / ``pointwise`` / ``none``), ``conv_encoder`` (``transformer`` / ``none``)
and ``conv_kernels``.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

from common.data.columns import COL_BASAL, COL_BOLUS, COL_CARB, COL_GLU
from common.model_spec import (
    announced_future_names,
    infer_batch_xy,
    register_family_spec,
)
from common.scalers import ScalerLike, extract_scalers_from_dataset
from conv_transformer.model import DEFAULT_KERNEL_SIZES, ConvTransformerModel


def parse_kernel_sizes(value: Any) -> tuple[int, ...]:
    """``"3,7,13,37"`` or ``[3, 7, 13, 37]`` -> ``(3, 7, 13, 37)``; empty means the default."""
    if value is None or value == "" or value == []:
        return DEFAULT_KERNEL_SIZES
    if isinstance(value, str):
        parts = [p for p in value.replace(" ", "").split(",") if p]
    else:
        parts = list(value)
    sizes = tuple(int(p) for p in parts)
    if not sizes or any(k < 1 for k in sizes):
        raise ValueError(f"--conv-kernels must be positive integers, got {value!r}")
    return sizes


@dataclass(frozen=True)
class ConvTransformerFamilySpec:
    kind: str = "conv_transformer"
    feature_names: Sequence[str] = ("glucose", "basal", "bolus", "carbs")
    n_features: int = 4
    value_columns: Mapping[str, str] = field(
        default_factory=lambda: {
            "glucose": COL_GLU,
            "basal": COL_BASAL,
            "bolus": COL_BOLUS,
            "carbs": COL_CARB,
        }
    )
    csv_column_aliases: Mapping[str, Sequence[str]] = field(
        default_factory=lambda: {
            "glucose": ("Glucose Value (mg/dL)", "Glucose (mg/dL)"),
            "basal": ("Basal Rate (U/h)",),
            "bolus": ("Bolus Insulin (U)",),
            "carbs": ("Carbohydrates (g)",),
        }
    )
    covariate_aliases: Mapping[str, Sequence[str]] = field(
        default_factory=lambda: {
            "basal": ("basal", "basal_rate", "basal rate", "basalrate"),
            "bolus": ("bolus", "bolus_insulin", "bolus insulin", "insulin"),
            "carbs": ("carbs", "carb", "carbohydrates", "carbohydrate"),
        }
    )
    # The projection and the head exist in every variant; ``stem.`` keys exist only when a
    # stem does, so they cannot fingerprint the family. Nothing else on the board has a
    # ``project.weight`` of shape (d_model, 4) next to a ``head.3.weight``.
    fingerprint_keys: Sequence[str] = ("project.weight", "head.0.weight", "head.3.weight")
    exclude_keys: Sequence[str] = ()
    ffill_bfill_columns: Sequence[str] = ("glucose", "basal")
    zero_fill_columns: Sequence[str] = ("bolus", "carbs")

    def announced_names(self, meta: Mapping[str, Any] | None) -> tuple[str, ...]:
        """The covariate channels a run declared as announced over the horizon.

        Read from the run's own metadata rather than from a flag, so a checkpoint is always
        rebuilt and scored through the interface it was fitted with. ``"none"`` and the
        empty string both mean past-only, which is what every wave-27 row before W27.4 was.
        """
        return announced_future_names(meta, self.feature_names)

    def announced_indices(self, meta: Mapping[str, Any] | None) -> tuple[int, ...]:
        """Those channels as positions in the window, which is how the model indexes them."""
        order = list(self.feature_names)
        return tuple(order.index(name) for name in self.announced_names(meta))

    def build_model(self, meta: Mapping[str, Any], device: torch.device) -> nn.Module:
        model = ConvTransformerModel(
            n_time_steps=int(meta.get("input_steps", 288)),
            n_features=self.n_features,
            d_model=int(meta.get("d_model", 96)),
            n_heads=int(meta.get("n_heads", 4)),
            ff_units=int(meta.get("ff_units", 384)),
            n_blocks=int(meta.get("n_blocks", 3)),
            prediction_horizon=int(meta.get("horizon", 24)),
            dropout=float(meta.get("dropout", 0.1)),
            stem=str(meta.get("conv_stem", "multiscale")),
            encoder=str(meta.get("conv_encoder", "transformer")),
            kernel_sizes=parse_kernel_sizes(meta.get("conv_kernels")),
            stem_blocks=int(meta.get("conv_stem_blocks", 2)),
            announced_channels=self.announced_indices(meta),
            min_input_steps=int(meta.get("min_input_steps", 0) or 0),
            post_gap_steps=int(meta.get("post_gap_steps", 0) or 0),
            gap_steps=int(meta.get("gap_steps", 48) or 48),
            # Both absent from every run before 2026-10-07, which rebuilds exactly as it trained.
            ragged_crop=str(meta.get("ragged_crop") or "window"),
            gap_covariates=tuple(list(self.feature_names).index(c) for c in (meta.get("gap_covariates") or ())),
            history_patch=int(meta.get("history_patch", 1) or 1),
        )
        return model.to(device)

    def extract_scalers(self, dataset: Any) -> dict[str, ScalerLike]:
        return extract_scalers_from_dataset(dataset, feature_names=self.feature_names)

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
        from common.data import SugarOneWindowDataset

        # A conditional arm's windows yield a third tensor holding what the announced
        # channels do over the horizon; a past-only arm's windows are byte-identical to
        # what every recorded row saw, because the tuple is empty and the dataset takes
        # the two-element path.
        announced = self.announced_names(meta)
        if fit_scalers or scalers is None:
            return SugarOneWindowDataset(
                df, input_steps, horizon, fit_scalers=True, window_stride=window_stride,
                known_future_channels=announced,
            )
        return SugarOneWindowDataset(
            df,
            input_steps,
            horizon,
            scaler_glucose=scalers["glucose"],
            scaler_basal=scalers["basal"],
            scaler_bolus=scalers["bolus"],
            scaler_carbs=scalers["carbs"],
            fit_scalers=False,
            window_stride=window_stride,
            known_future_channels=announced,
        )

    def infer_batch(
        self,
        model: nn.Module,
        batch: Any,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return infer_batch_xy(model, batch, device)


CONV_TRANSFORMER_SPEC = ConvTransformerFamilySpec()
register_family_spec(CONV_TRANSFORMER_SPEC)
