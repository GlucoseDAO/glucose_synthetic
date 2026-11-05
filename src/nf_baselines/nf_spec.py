"""NeuralForecast family metadata (features, build, scaler extract).

One family covers every supported architecture; ``meta["nf_arch"]`` says which.
Covariate handling, fill rules and scalers are SugarOne's, so an NF run and a
SugarOne run are scored on identical inputs.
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
from nf_baselines.nf_model import NFWindowModel

DEFAULT_NF_ARCH: str = "NHITS"


@dataclass(frozen=True)
class NeuralForecastFamilySpec:
    kind: str = "nf"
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
    # NF state-dict keys vary by architecture, so a checkpoint is never
    # identified by fingerprint: `--model-type nf` (or meta) must say so.
    fingerprint_keys: Sequence[str] = ()
    exclude_keys: Sequence[str] = ()
    ffill_bfill_columns: Sequence[str] = ("glucose", "basal")
    zero_fill_columns: Sequence[str] = ("bolus", "carbs")

    def announced_names(self, meta: Mapping[str, Any] | None) -> tuple[str, ...]:
        """The channels this run declared as announced over the horizon, or ``()``."""
        return announced_future_names(meta, self.feature_names)

    def static_schema(self, meta: Mapping[str, Any] | None) -> Mapping[str, Any]:
        """The fitted origin-time metadata encoder a run carries, or an empty dict.

        The key is the one ``metabonet submit`` already reads to decide whether to
        build a metadata block at inference, so a run that records it gets the same
        columns at scoring time that it trained on. A run without metadata records
        nothing and the static path stays absent.
        """
        meta = meta or {}
        schema = meta.get("static_schema") or meta.get("citras_metadata_schema") or {}
        if not isinstance(schema, Mapping):
            raise ValueError(f"the run's metadata schema must be a mapping, got {schema!r}")
        return schema

    def build_model(self, meta: Mapping[str, Any], device: torch.device) -> nn.Module:
        nf_kwargs = meta.get("nf_kwargs") or {}
        if not isinstance(nf_kwargs, Mapping):
            raise ValueError(f"meta['nf_kwargs'] must be a mapping, got {nf_kwargs!r}")
        model = NFWindowModel(
            arch=str(meta.get("nf_arch", DEFAULT_NF_ARCH)),
            input_steps=int(meta.get("input_steps", 128)),
            horizon=int(meta.get("horizon", 12)),
            feature_names=self.feature_names,
            nf_kwargs=nf_kwargs,
            seed=int(meta.get("seed", 42)),
            # Read back from the run's own metadata rather than from a flag, so a
            # checkpoint is always rebuilt through the interface it was fitted
            # with. Empty for every past-only row, which is all of them so far.
            future_channels=self.announced_names(meta),
            future_dropout=float(meta.get("future_dropout", 0.0) or 0.0),
            static_schema=self.static_schema(meta),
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
        # channels do over the horizon; a past-only arm's windows are byte-identical
        # to what every recorded NeuralForecast row saw, because the tuple is empty
        # and the dataset takes the two-element path.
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
            scaler_glucose=scalers["glucose"],  # type: ignore[arg-type]
            scaler_basal=scalers["basal"],  # type: ignore[arg-type]
            scaler_bolus=scalers["bolus"],  # type: ignore[arg-type]
            scaler_carbs=scalers["carbs"],  # type: ignore[arg-type]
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


NF_SPEC = NeuralForecastFamilySpec()
register_family_spec(NF_SPEC)
