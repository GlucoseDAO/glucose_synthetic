"""CITRAS-FM family spec — the same data pipeline and trainer as every model here.

A fine-tuned row is only comparable to SugarOne's and KANMixer's if it was
produced the same way: same canonical splits, same holdout, same validation
fraction, same sampler, same early stopping, same run directory. Routing
CITRAS-FM through ``ModelFamilySpec`` buys all of that, instead of a bespoke
loop that quietly used its own protocol.

Two things are genuinely specific to this model and are handled here rather than
by deviating from the shared trainer:

* **Identity scalers.** CITRAS-FM normalises its own context, so it must see raw
  mg/dL. The spec supplies scalers whose transform is the identity, which keeps
  the persisted-scaler contract intact -- ``submit`` applies them at inference
  and gets raw values back, exactly as training saw them.
* **A point-forecast wrapper.** The trainer's contract is ``model(x) -> (B, H)``
  and its loss is the project's own (``--loss mse`` / ``dts_a``). The wrapper
  returns the median of CITRAS-FM's quantile head, so the loss every other model
  is trained under applies unchanged. The model's native quantile objective is
  therefore not used during fine-tuning; comparability was the higher priority.

**Covariates ride the past-only route by default, and the announced-future route
on request.** Basal, bolus and carbs enter as observed (past-only) covariates
whenever ``future_channels`` is empty, which is the default and is how all 89
rows on our leaderboard were produced. An arm that names channels additionally
fills CITRAS-FM's own ``known_cov`` stream, which spans ``[1, L + H]`` and is
what Shifted Attention was built for — code item C13, and the mechanism wave 22
spends the future-covariate lever through. The competition permits this and asks
only that a submission declare it: the toolkit README names "planned insulin
doses or announced carbs", and the live board publishes each row's answer to
*Used Forward-Looking Input?*. What a run declares in the leaderboard's
``future_cov`` column is exactly the channel list it named, and glucose can
never be one of them. See :meth:`CitrasWindowModel._known_block` for how absence
is encoded, and EXECUTION_PLAN wave 17 for why *future basal* is a different and
more doubtful proposition than announced carbohydrates.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from citras.adapt import (
    ADAPT_FROZEN,
    ADAPT_FULL,
    CITRAS_ADAPT_MODES,
    CITRAS_LORA_TARGETS,
    trainable_parameter_names,
)
from common.data.columns import COL_BASAL, COL_BOLUS, COL_CARB, COL_GLU
from common.model_spec import infer_batch_xy, register_family_spec
from common.scalers import ScalerLike

# The window layout of ``SugarOneWindowDataset``: channel 0 is glucose (the
# forecast target), 1..3 are basal, bolus, carbs. Spelled here rather than
# imported from ``citras.predictor`` so building a model never pulls in the
# weights manifest that module resolves at import time.
TARGET_CHANNEL: int = 0
CHANNEL_NAMES: tuple[str, ...] = ("glucose", "basal", "bolus", "carbs")


def meta_future_channels(meta: Mapping[str, Any] | None) -> tuple[str, ...]:
    """Announced-future channel names a run's metadata declares, or ``()``.

    Accepts the comma-separated string the CLI passes and the list a recipe or a
    reloaded ``tuning_meta.json`` holds, because ``submit`` rebuilds a model from
    the run's own metadata and must arrive at the same channels training used —
    a mismatch there would score a checkpoint through an interface it was never
    fitted with. ``none`` spells the empty list, matching the leaderboard's
    ``future_cov`` column.
    """
    if not meta:
        return ()
    raw = meta.get("future_channels", meta.get("citras_future_channels", ()))
    if raw is None:
        return ()
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.replace(";", ",").split(",")]
    else:
        parts = [str(p).strip() for p in raw]
    return tuple(p for p in parts if p and p.lower() != "none")


def future_channel_indices(names: Sequence[str]) -> tuple[int, ...]:
    """Channel positions for announced-future channel *names*, in window order.

    The name is what an arm writes and what the leaderboard's ``future_cov``
    column records; the index is what the model slices with. Converting in one
    place keeps a recipe that says ``carbs`` and a row that declares ``carbs``
    from ever meaning two different columns.
    """
    out: list[int] = []
    for name in names:
        key = str(name).strip().lower()
        if not key:
            continue
        if key not in CHANNEL_NAMES:
            raise ValueError(
                f"unknown future channel {name!r}; expected one of "
                f"{list(CHANNEL_NAMES[1:])}"
            )
        index = CHANNEL_NAMES.index(key)
        if index == TARGET_CHANNEL:
            raise ValueError(
                "glucose cannot be an announced-future channel: it is the target"
            )
        if index not in out:
            out.append(index)
    return tuple(out)


def apply_adaptation(model: nn.Module, *, adapt: str, lora_rank: int) -> nn.Module:
    """Restrict what fine-tuning updates, and say so out loud.

    Reload works by reconstruction, not by merging: ``submit`` calls
    ``build_model`` with the run's own ``tuning_meta.json``, so a LoRA run
    rebuilds the same peft-wrapped module and its saved state dict loads by key.
    That costs nothing extra but has one consequence worth knowing -- peft
    renames every parameter (``base_model.model.``...), so a LoRA checkpoint is
    identified by its metadata, not by :attr:`CitrasFamilySpec.fingerprint_keys`.
    ``--model-type auto`` on a LoRA run with no metadata will not find it.
    """
    if adapt not in CITRAS_ADAPT_MODES:
        raise ValueError(f"citras_adapt must be one of {CITRAS_ADAPT_MODES}, got {adapt!r}")
    if adapt == ADAPT_FULL:
        return model
    if adapt == ADAPT_FROZEN:
        keep = set(trainable_parameter_names([n for n, _ in model.named_parameters()],
                                             adapt=ADAPT_FROZEN))
        if not keep:
            raise RuntimeError(
                "citras_adapt=frozen selected no parameters; the checkpoint's head "
                "is not where this expects it. Refusing to train the whole model "
                "under a label that says otherwise."
            )
        for name, param in model.named_parameters():
            param.requires_grad = name in keep
        return model

    # LoRA. peft silently falls back to full tuning if no target matches, which
    # would score a full fine-tune as an adapter arm, so assert the count.
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(
        r=lora_rank,
        lora_alpha=2 * lora_rank,
        lora_dropout=0.05,
        bias="none",
        target_modules=list(CITRAS_LORA_TARGETS),
    )
    adapted = get_peft_model(model, config)
    n_lora = sum(1 for name, _ in adapted.named_parameters() if "lora_" in name)
    if n_lora == 0:
        raise RuntimeError(
            f"LoRA matched no modules among {CITRAS_LORA_TARGETS}; peft would "
            "have fine-tuned everything and the row would be mislabelled."
        )
    return adapted


def count_trainable(model: nn.Module) -> tuple[int, int]:
    """``(trainable, total)`` parameters — recorded, not just echoed."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def identity_scaler() -> Any:
    """A MinMaxScaler whose transform is the identity (``scale_=1``, ``min_=0``)."""
    from sklearn.preprocessing import MinMaxScaler

    scaler = MinMaxScaler()
    scaler.fit(np.array([[0.0], [1.0]]))
    return scaler


class CitrasWindowModel(nn.Module):
    """``(B, L, C)`` raw mg/dL windows in, ``(B, horizon)`` median forecast out.

    Wraps the pretrained checkpoint so the shared trainer sees the same contract
    it sees for SugarOne or KANMixer.
    """

    def __init__(
        self,
        backbone: nn.Module,
        *,
        horizon: int,
        covariates: bool,
        covariate_channels: Sequence[int] = (1, 2, 3),
        future_channels: Sequence[int] = (),
        future_dropout: float = 0.0,
        metadata_schema: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.horizon = int(horizon)
        self.covariates = bool(covariates)
        self.covariate_channels = tuple(covariate_channels)
        if TARGET_CHANNEL in tuple(int(c) for c in future_channels):
            raise ValueError(
                f"future_channels may not contain the target channel "
                f"{TARGET_CHANNEL}: that is the glucose value being forecast"
            )
        self.future_channels = tuple(int(c) for c in future_channels)
        if not 0.0 <= float(future_dropout) <= 1.0:
            raise ValueError(f"future_dropout must be in [0, 1], got {future_dropout}")
        self.future_dropout = float(future_dropout)
        self.metadata_schema = dict(metadata_schema or {})
        if self.metadata_schema.get("fields"):
            from citras.metadata import MetadataHead

            self.metadata_head = MetadataHead(self.metadata_schema, self.horizon)
        quantiles = list(backbone.quantiles)
        self._median = (
            quantiles.index(0.5) if 0.5 in quantiles else len(quantiles) // 2
        )

    def forward(
        self, x: torch.Tensor, future: torch.Tensor | None = None
    ) -> torch.Tensor:
        """``(B, L, C)`` history, optionally ``(B, H, C)`` announced future, to ``(B, H)``.

        ``future`` carries what the user told us before the fact for the channels
        named in ``future_channels`` — an announced meal. It is optional and
        defaults to absent, so the trainer's ``model(x)`` contract is unchanged
        and a past-only arm behaves exactly as it did before this existed.
        """
        batch, steps, _ = x.shape
        target = x[:, :, 0:1]
        past_feat = (
            x[:, :, list(self.covariate_channels)]
            if self.covariates
            else x.new_empty(batch, steps, 0)
        )
        feat = self._known_block(x, future)
        _dec_out, pred = self.backbone(target, past_feat, feat)
        forecast = pred[:, : self.horizon, 0, self._median]
        if hasattr(self, "metadata_head"):
            forecast = forecast + self.metadata_head(x[:, -1, 4:], forecast, x[:, -1, :1])
        return forecast

    def load_initial_state(self, state: Mapping[str, torch.Tensor], source: Any) -> None:
        """Permit exactly one migration: an old CITRAS state gains a new metadata head.

        Backbone mismatches still fail strictly. Reloading a metadata checkpoint
        also checks the vocabulary, because equal embedding shapes are not proof
        that category IDs mean the same thing.
        """
        import json
        from pathlib import Path

        current = self.state_dict()
        old_head = any(k.startswith("metadata_head.") for k in state)
        if old_head:
            meta_path = Path(source).parent / "tuning_meta.json"
            saved = json.loads(meta_path.read_text()).get("citras_metadata_schema")
            if saved != self.metadata_schema:
                raise ValueError("Warm-start metadata vocabulary/scales differ from the parent checkpoint")
        missing = set(current) - set(state)
        extra = set(state) - set(current)
        permitted = {k for k in current if k.startswith("metadata_head.")} if not old_head else set()
        if extra or missing - permitted:
            raise ValueError(f"CITRAS warm-start mismatch: missing={missing - permitted}, unexpected={extra}")
        # strict loading validates every old tensor shape too. Only the new
        # branch's intentionally initialized tensors are supplied from current.
        self.load_state_dict({**{k: current[k] for k in missing}, **state}, strict=True)

    def _known_block(
        self, x: torch.Tensor, future: torch.Tensor | None
    ) -> torch.Tensor:
        """CITRAS-FM's ``known_cov`` over ``[1, L + H]``, or a width-0 placeholder.

        This is code item C13. ``CitrasFM.forecast_batch`` has always taken a
        ``known_cov`` argument spanning the history **and** the horizon, and
        Shifted Attention is the cross-variate mechanism the CITRAS paper built
        for exactly such a stream; until now nothing here could fill it, and
        ``feat`` was a width-0 tensor on every call.

        The block is the channel's observed past joined to its announced horizon,
        because the model is told one channel over both spans and reads them as
        one series.

        **NaN is how absence is expressed, and it is the whole
        graceful-degradation mechanism.** Nobody announces every meal — measured
        on the live template, an announced carbohydrate entry falls inside the
        two-hour horizon for only 31.5 % of scored origins — so an arm that had
        only ever seen a filled block would be useless on the other 68.5 %.
        During training a fraction ``future_dropout`` of windows therefore have
        their horizon written to NaN, and the model learns both regimes and
        learns to tell which one it is in. It **defaults to 0**, so an arm is
        trained on exactly the block it was handed and hiding part of the input
        is a choice the run has to make and record, the same way naming the
        channels is; an arm that has to degrade gracefully asks for it. The cost
        of leaving it at 0 is the flip side of the paragraph above: the model
        never sees an all-missing block during training and meets its first one
        at inference, on the majority of origins. CITRAS reads that encoding natively:
        its causal patch scaler is NaN-aware, its embedding replaces NaN with
        zero and appends an explicit is-missing indicator channel, and a channel
        that is NaN throughout is masked out by ``feat_pad_mask``. The past half
        is never dropped — it is ordinary history the model already has through
        the observed-covariate route.
        """
        batch, steps, _ = x.shape
        if not self.future_channels:
            return x.new_empty(batch, steps + self.horizon, 0)
        if future is None:
            # The arm names channels but this call has nothing announced, which
            # is what inference on an origin with no declared meal looks like.
            # An all-NaN horizon is the honest encoding of that, not an error.
            ahead = x.new_full(
                (batch, self.horizon, len(self.future_channels)), float("nan")
            )
        else:
            if future.shape[1] != self.horizon:
                raise ValueError(
                    f"announced future spans {future.shape[1]} steps, "
                    f"horizon is {self.horizon}"
                )
            ahead = future[:, :, list(self.future_channels)].float()
        if self.training and self.future_dropout > 0:
            drop = torch.rand(batch, 1, 1, device=ahead.device) < self.future_dropout
            ahead = torch.where(drop, torch.full_like(ahead, float("nan")), ahead)
        past = x[:, :, list(self.future_channels)].float()
        return torch.cat([past, ahead], dim=1)


@dataclass(frozen=True)
class CitrasFamilySpec:
    kind: str = "citras"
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
    # Fingerprints are matched against STATE-DICT keys, not tuning_meta. This was
    # ``("citras_base_model",)`` -- a tuning_meta key, so the fallback could never
    # fire and `--model-type auto` failed on a checkpoint whose meta was missing.
    # `backbone.` is CitrasWindowModel's prefix; the rest is CITRAS-FM's own
    # embedding block, verified against the pinned checkpoint's 158 keys.
    fingerprint_keys: Sequence[str] = (
        "backbone.model.embedding.residual_block.hidden_layer.0.weight",
    )
    exclude_keys: Sequence[str] = ()
    ffill_bfill_columns: Sequence[str] = ("glucose", "basal")
    zero_fill_columns: Sequence[str] = ("bolus", "carbs")

    def build_model(self, meta: Mapping[str, Any], device: torch.device) -> nn.Module:
        from citras.predictor import DEFAULT_CITRAS_MODEL, load_citras_model

        base = str(meta.get("citras_base_model") or DEFAULT_CITRAS_MODEL)
        backbone = load_citras_model(
            base,
            device=str(device),
            revision=meta.get("citras_revision"),
            cache_dir=meta.get("citras_cache_dir"),
        )
        backbone.train()
        model = CitrasWindowModel(
            backbone,
            horizon=int(meta.get("horizon", 24)),
            covariates=bool(meta.get("citras_covariates", False)),
            future_channels=future_channel_indices(meta_future_channels(meta)),
            future_dropout=float(meta.get("future_dropout", 0.0)),
            metadata_schema=meta.get("citras_metadata_schema"),
        )
        model = apply_adaptation(
            model,
            adapt=str(meta.get("citras_adapt", ADAPT_FULL)),
            lora_rank=int(meta.get("citras_lora_rank", 8)),
        )
        return model.to(device)

    def extract_scalers(self, dataset: Any) -> dict[str, ScalerLike]:
        # Identity, to match build_window_dataset: the persisted scalers must be
        # the ones inference applies, and this model wants raw mg/dL.
        _ = dataset
        return {name: identity_scaler() for name in self.feature_names}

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

        _ = fit_scalers
        use = scalers or {name: identity_scaler() for name in self.feature_names}
        return SugarOneWindowDataset(
            df,
            input_steps,
            horizon,
            scaler_glucose=use["glucose"],
            scaler_basal=use["basal"],
            scaler_bolus=use["bolus"],
            scaler_carbs=use["carbs"],
            fit_scalers=False,
            window_stride=window_stride,
            # Empty unless the arm named channels, which is what keeps every
            # past-only CITRAS row on exactly the windows it was scored on.
            known_future_channels=meta_future_channels(meta),
        )

    def infer_batch(
        self,
        model: nn.Module,
        batch: Any,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return infer_batch_xy(model, batch, device)


CITRAS_SPEC = CitrasFamilySpec()
register_family_spec(CITRAS_SPEC)
