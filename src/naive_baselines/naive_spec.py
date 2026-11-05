"""Naive-baseline family metadata (features, build, scaler extract).

One family covers persistence and both trend variants; ``meta["naive_method"]``
says which. Covariate handling, fill rules and scalers are SugarOne's, so a
naive run and a SugarOne run are scored on identical inputs -- which is the
only reason the floor it reports is worth reading.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

from common.data.columns import COL_BASAL, COL_BOLUS, COL_CARB, COL_GLU
from common.model_spec import infer_batch_xy, register_family_spec
from common.scalers import ScalerLike, extract_scalers_from_dataset
from naive_baselines.naive_model import (
    DEFAULT_SLOPE_STEPS,
    METHOD_PERSISTENCE,
    NaiveWindowModel,
)

DEFAULT_NAIVE_METHOD: str = METHOD_PERSISTENCE


@dataclass(frozen=True)
class NaiveFamilySpec:
    kind: str = "naive"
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
    # Three scalars and nothing else: no learned family carries this exact set,
    # so a naive checkpoint is identifiable without an explicit --model-type.
    fingerprint_keys: Sequence[str] = ("gain", "phi_raw", "bias")
    exclude_keys: Sequence[str] = ()
    ffill_bfill_columns: Sequence[str] = ("glucose", "basal")
    zero_fill_columns: Sequence[str] = ("bolus", "carbs")

    def build_model(self, meta: Mapping[str, Any], device: torch.device) -> nn.Module:
        model = NaiveWindowModel(
            method=str(meta.get("naive_method", DEFAULT_NAIVE_METHOD)),
            input_steps=int(meta.get("input_steps", 128)),
            horizon=int(meta.get("horizon", 12)),
            feature_names=self.feature_names,
            slope_steps=int(meta.get("naive_slope_steps", DEFAULT_SLOPE_STEPS)),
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

        _ = meta
        if fit_scalers or scalers is None:
            return SugarOneWindowDataset(
                df, input_steps, horizon, fit_scalers=True, window_stride=window_stride
            )
        return SugarOneWindowDataset(
            df,
            input_steps,
            horizon,
            scaler_glucose=scalers["glucose"],  # type: ignore[arg-type]
            scaler_basal=scalers["basal"],  # type: ignore[arg-type]
            scaler_bolus=scalers["bolus"],  # type: ignore[arg-type]
            scaler_carbs=scalers["carbs"],  # type: ignore[arg-type]
            fit_scalers=False,
            window_stride=window_stride,
        )

    def infer_batch(
        self,
        model: nn.Module,
        batch: Any,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return infer_batch_xy(model, batch, device)


NAIVE_SPEC = NaiveFamilySpec()
register_family_spec(NAIVE_SPEC)
