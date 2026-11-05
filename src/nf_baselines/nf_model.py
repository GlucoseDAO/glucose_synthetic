"""NeuralForecast architectures behind the repo's ``(B, T, C)`` window contract.

NeuralForecast ships no pretrained forecasting weights — it is an architecture
library (``docs/metabonet/models/FOUNDATION_MODELS.md`` section 5). So this module
borrows the architecture and nothing else: windowing, scaling, the training
loop, checkpoints and the competition metrics all stay the repo's own. An NF
run therefore writes the same run directory as SugarOne and goes through
``glucose metabonet submit`` unchanged.

Channel order follows the SugarOne family: channel 0 is glucose (the target),
the remaining channels are historical exogenous covariates. A run that also
carries origin-time patient metadata appends it after those channels, constant
along the time axis, which is the layout ``metabonet submit`` builds and the one
the saved covariate-screen windows already use.

**Three inputs, and NeuralForecast keeps them apart on purpose.** ``hist_exog``
is what was observed up to the forecast origin, ``futr_exog`` is what is known
over the history *and* the horizon, and ``stat_exog`` is what does not vary with
time at all. Until code item W24.B this wrapper filled only the first and passed
``futr_exog=None`` and ``stat_exog=None`` on every call, so the two
architectures on this board built around a known future -- the Temporal Fusion
Transformer and the Temporal Convolutional Network -- were run past-only.

**Unknown is not zero, and that is why every conditional stream is a pair.**
NeuralForecast has no missing-value encoding: its layers consume a dense float
tensor, and a NaN would propagate through the whole forecast rather than being
masked. So an announced channel enters as two columns, the value and an
availability flag, and an unannounced step is ``(0, 0)`` where an announcement of
zero carbohydrates is ``(0, 1)``. That distinction is the defect on record
against CITRAS-FM's ``known_cov`` stream, which can only write NaN and therefore
cannot say *nothing was announced* in a form every downstream layer respects.
The same pairing carries origin-time metadata: a numeric field arrives as its
value and a was-it-recorded flag, and a categorical field is one-hot over its
fitted levels plus explicit *missing* and *unseen* columns, so an absent CGM
device is its own input rather than the first device in the vocabulary.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

# NF's own temporal scaler is disabled: the repo scales windows before the model
# sees them, and `metabonet submit` inverts those same scalers afterwards.
NF_SCALER_TYPE: str = "identity"

#: Suffix separating an announced channel's future column from the historical
#: column of the same name. NeuralForecast resolves ``hist_exog_list`` and
#: ``futr_exog_list`` in one namespace, so ``carbs`` cannot appear in both.
FUTURE_SUFFIX: str = "_ahead"

#: Suffix marking an availability column: 1 where the value beside it is a real
#: observation or a real announcement, 0 where nothing is known.
KNOWN_SUFFIX: str = "_known"


def static_exog_columns(
    schema: Mapping[str, Any] | None,
) -> tuple[tuple[str, ...], int]:
    """``(column names NeuralForecast sees, width of the encoded block in x)``.

    The *encoded block* is what ``citras.metadata.encode_metadata`` writes and
    what ``metabonet submit`` concatenates onto the window: a numeric field takes
    two slots, its standardised value and a was-it-recorded flag, and a
    categorical field takes one slot holding an integer code where 0 means
    missing, 1 means a level the fitted vocabulary never saw, and 2 onward are
    the fitted levels in order.

    Those codes are **not** what NeuralForecast is handed. The Temporal Fusion
    Transformer declares ``EXOGENOUS_CAT = False`` in NeuralForecast 3.2.2, so it
    has no embedding for a categorical column and would read the code as a
    continuous number -- which would assert that one insulin type lies between
    two others. The codes are therefore expanded to one-hot here, with the
    missing and unseen buckets kept as columns of their own.
    """
    if not schema or not schema.get("fields"):
        return (), 0
    names: list[str] = []
    width = 0
    for field in schema["fields"]:
        name = str(field["name"])
        if field["kind"] == "numeric":
            names.extend([name, f"{name}{KNOWN_SUFFIX}"])
            width += 2
        else:
            levels = [str(level) for level in field["levels"]]
            names.extend(
                [f"{name}_missing", f"{name}_unseen", *[f"{name}_{lv}" for lv in levels]]
            )
            width += 1
    return tuple(names), width


def nf_arch_names() -> tuple[str, ...]:
    """Univariate, non-recurrent NeuralForecast architectures we can drive."""
    import neuralforecast.models as nf_models

    names = []
    for name in nf_models.__all__:
        cls = getattr(nf_models, name)
        if getattr(cls, "MULTIVARIATE", False) or getattr(cls, "RECURRENT", False):
            continue
        names.append(name)
    return tuple(sorted(names))


def resolve_nf_class(arch: str) -> type:
    """Look up a NeuralForecast model class by (case-insensitive) name."""
    import neuralforecast.models as nf_models

    lookup = {name.lower(): name for name in nf_models.__all__}
    key = str(arch).strip().lower()
    if key not in lookup:
        raise ValueError(
            f"Unknown NeuralForecast architecture {arch!r}. "
            f"Known: {', '.join(nf_arch_names())}"
        )
    cls = getattr(nf_models, lookup[key])
    if getattr(cls, "MULTIVARIATE", False):
        raise ValueError(
            f"{lookup[key]} is multivariate (forecasts all series jointly); "
            "the window contract here is one series per sample."
        )
    if getattr(cls, "RECURRENT", False):
        raise ValueError(
            f"{lookup[key]} is recurrent; its windows batch carries "
            "horizon-length exogenous inputs, which this wrapper does not build."
        )
    return cls


class NFWindowModel(nn.Module):
    """Wrap one NeuralForecast architecture as ``(B, T, C) -> (B, H)``.

    Inputs and outputs are in scaled space, exactly like ``SugarOneModel``:
    the caller's glucose scaler inverts the forecast.
    """

    def __init__(
        self,
        *,
        arch: str,
        input_steps: int,
        horizon: int,
        feature_names: Sequence[str],
        nf_kwargs: Mapping[str, Any] | None = None,
        seed: int = 42,
        future_channels: Sequence[str] = (),
        future_dropout: float = 0.0,
        static_schema: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        from neuralforecast.losses.pytorch import MAE

        cls = resolve_nf_class(arch)
        self.arch = cls.__name__
        self.input_steps = int(input_steps)
        self.horizon = int(horizon)
        self.feature_names = tuple(str(f) for f in feature_names)
        if not self.feature_names:
            raise ValueError("feature_names must name at least the target channel")
        self.target_name = self.feature_names[0]

        covariates = self.feature_names[1:]
        supports_hist = bool(getattr(cls, "EXOGENOUS_HIST", False))
        self.hist_exog = tuple(covariates) if supports_hist else ()
        self.drops_covariates = bool(covariates) and not supports_hist

        self.future_channels = self._resolve_future_channels(cls, future_channels)
        self.future_indices = tuple(
            self.feature_names.index(name) for name in self.future_channels
        )
        if not 0.0 <= float(future_dropout) <= 1.0:
            raise ValueError(
                f"future_dropout must be in [0, 1], got {future_dropout}"
            )
        self.future_dropout = float(future_dropout)
        self.futr_exog_names: tuple[str, ...] = tuple(
            part
            for name in self.future_channels
            for part in (
                f"{name}{FUTURE_SUFFIX}",
                f"{name}{FUTURE_SUFFIX}{KNOWN_SUFFIX}",
            )
        )

        self.static_schema = dict(static_schema) if static_schema else {}
        self.stat_exog_names, self.static_input_width = static_exog_columns(
            self.static_schema
        )
        if self.stat_exog_names and not bool(getattr(cls, "EXOGENOUS_STAT", False)):
            raise ValueError(
                f"{self.arch} declares EXOGENOUS_STAT=False: it has no static input, "
                f"so the origin-time metadata this run carries would be dropped while "
                f"the row still claimed it. Choose an architecture with a static path."
            )
        self.expected_channels = len(self.feature_names) + self.static_input_width

        kwargs: dict[str, Any] = {
            "h": self.horizon,
            "input_size": self.input_steps,
            "scaler_type": NF_SCALER_TYPE,
            "loss": MAE(),
            "random_seed": int(seed),
        }
        if self.hist_exog:
            kwargs["hist_exog_list"] = list(self.hist_exog)
        if self.futr_exog_names:
            kwargs["futr_exog_list"] = list(self.futr_exog_names)
        if self.stat_exog_names:
            kwargs["stat_exog_list"] = list(self.stat_exog_names)
        kwargs.update(dict(nf_kwargs or {}))
        self.nf_kwargs = {
            k: v for k, v in kwargs.items() if k not in ("loss",)
        }
        self.nf = cls(**kwargs)

    def _resolve_future_channels(
        self, cls: type, future_channels: Sequence[str]
    ) -> tuple[str, ...]:
        """Validate the announced channel list against the window and the architecture.

        Three refusals, each because the alternative is a row that claims
        something the run did not do: the forecast target can never be announced,
        a name that is not a channel of this window cannot be sliced, and an
        architecture without a future input must not be handed one and have it
        quietly dropped.
        """
        names = tuple(str(name).strip() for name in future_channels)
        names = tuple(n for n in names if n and n.lower() != "none")
        if not names:
            return ()
        if self.target_name in names:
            raise ValueError(
                f"{self.target_name!r} cannot be an announced-future channel: it is "
                f"the value being forecast"
            )
        unknown = [n for n in names if n not in self.feature_names]
        if unknown:
            raise ValueError(
                f"future_channels {unknown} are not channels of this family's window "
                f"{list(self.feature_names)}"
            )
        if not bool(getattr(cls, "EXOGENOUS_FUTR", False)):
            raise ValueError(
                f"{self.arch} declares EXOGENOUS_FUTR=False: it has no announced-future "
                f"input, so {list(names)} would be dropped while the leaderboard row "
                f"still declared them. Architectures that can read it include TFT and TCN."
            )
        deduped: list[str] = []
        for name in names:
            if name not in deduped:
                deduped.append(name)
        return tuple(deduped)

    def build_futr_exog(
        self, x: torch.Tensor, future: torch.Tensor | None
    ) -> torch.Tensor:
        """``(B, L + H, 2F)``: each announced channel's value and its availability.

        NeuralForecast's future stream spans the history and the horizon, because
        the model reads one channel across both and the past half is what tells it
        what the announced half means. The past half is the channel's own observed
        history and is available wherever the window holds a reading; the horizon
        half is what the patient announced.

        ``future`` is the ``(B, H, C)`` block ``MultichannelWindowDataset`` yields
        and ``metabonet submit`` rebuilds, in the window's own channel layout with
        NaN wherever nothing was announced. ``None`` means this call has nothing
        announced at all, which is what inference at an origin with no declared
        meal looks like: every horizon step reads *unavailable*, which is a case
        the model was trained on rather than an error.

        No NaN ever leaves this method. A value with nothing behind it is written
        as zero and its availability column says so, which is the only encoding
        NeuralForecast's dense layers can consume without poisoning the forecast.
        """
        batch = x.shape[0]
        index = list(self.future_indices)
        past_values = x[:, :, index]
        past_known = torch.isfinite(past_values).to(past_values.dtype)
        past_values = torch.nan_to_num(past_values, nan=0.0, posinf=0.0, neginf=0.0)

        if future is None:
            ahead_values = x.new_zeros((batch, self.horizon, len(index)))
            ahead_known = torch.zeros_like(ahead_values)
        else:
            if future.ndim != 3 or future.shape[-1] != len(self.feature_names):
                raise ValueError(
                    f"Expected a (B, {self.horizon}, {len(self.feature_names)}) announced "
                    f"block in the window's channel layout, got {tuple(future.shape)}"
                )
            if future.shape[1] != self.horizon:
                raise ValueError(
                    f"the announced block covers {future.shape[1]} steps but the head "
                    f"forecasts {self.horizon}"
                )
            ahead_values = future[:, :, index].to(past_values.dtype)
            ahead_known = torch.isfinite(ahead_values).to(ahead_values.dtype)
            ahead_values = torch.nan_to_num(
                ahead_values, nan=0.0, posinf=0.0, neginf=0.0
            )

        if self.training and self.future_dropout > 0:
            # Whole-window, exactly as CITRAS-FM hides its announced block: nobody
            # announces every meal, so an arm that only ever saw a filled horizon
            # would meet its first empty one at inference. The past half is never
            # hidden -- it is ordinary history the model already has.
            hide = (
                torch.rand(batch, 1, 1, device=ahead_values.device)
                < self.future_dropout
            )
            ahead_values = torch.where(hide, torch.zeros_like(ahead_values), ahead_values)
            ahead_known = torch.where(hide, torch.zeros_like(ahead_known), ahead_known)

        values = torch.cat([past_values, ahead_values], dim=1)
        known = torch.cat([past_known, ahead_known], dim=1)
        # Interleaved into value/availability pairs, in the order futr_exog_names
        # declares, so a column NeuralForecast reads always means what its name says.
        pairs = torch.stack([values, known], dim=-1)
        return pairs.reshape(values.shape[0], values.shape[1], 2 * len(index))

    def build_stat_exog(self, x: torch.Tensor) -> torch.Tensor | None:
        """``(B, S)`` origin-time metadata, or ``None`` when the run carries none.

        The encoded block rides on the window's trailing channels, constant along
        time, so it is read at the origin -- the last history step -- and nothing
        about it can depend on a value after it. Categorical codes are expanded to
        one-hot including their missing and unseen buckets; a code outside the
        fitted vocabulary lands in *unseen*, which is what that bucket is for.
        """
        if not self.stat_exog_names:
            return None
        raw = x[:, -1, len(self.feature_names) :]
        columns: list[torch.Tensor] = []
        offset = 0
        for field in self.static_schema["fields"]:
            if field["kind"] == "numeric":
                value = raw[:, offset]
                known = raw[:, offset + 1]
                # A field the encoder marked absent contributes no value, so a
                # missing age can never be read as an age that happens to be zero.
                columns.extend([torch.where(known > 0, value, torch.zeros_like(value)), known])
                offset += 2
            else:
                n_states = len(field["levels"]) + 2
                codes = raw[:, offset].round().long()
                codes = torch.where(
                    (codes < 0) | (codes >= n_states), torch.ones_like(codes), codes
                )
                columns.append(F.one_hot(codes, num_classes=n_states).to(raw.dtype))
                offset += 1
        return torch.cat([c if c.ndim == 2 else c.unsqueeze(-1) for c in columns], dim=-1)

    def forward(
        self, x: torch.Tensor, future: torch.Tensor | None = None
    ) -> torch.Tensor:
        """``(B, T, C)`` history, optionally ``(B, H, C)`` announced future, to ``(B, H)``.

        ``future`` defaults to absent, so the trainer's ``model(x)`` contract is
        unchanged and a past-only arm behaves exactly as it did before the
        announced route existed.
        """
        if x.ndim != 3:
            raise ValueError(f"Expected (B, T, C) windows, got {tuple(x.shape)}")
        if x.shape[1] != self.input_steps:
            raise ValueError(
                f"Expected {self.input_steps} history steps, got {x.shape[1]}"
            )
        if x.shape[2] != self.expected_channels:
            raise ValueError(
                f"Expected {self.expected_channels} channels "
                f"({len(self.feature_names)} window channels plus "
                f"{self.static_input_width} static metadata columns), got {x.shape[2]}"
            )
        if future is not None and not self.future_channels:
            raise ValueError(
                "this NeuralForecast model was built past-only (no future_channels) and "
                "cannot be handed an announced block; rebuild it from a run whose "
                "metadata names --future-channels"
            )
        insample_y = x[:, :, :1]
        hist_exog = x[:, :, 1 : len(self.feature_names)] if self.hist_exog else None
        windows_batch = {
            "insample_y": insample_y,
            "insample_mask": torch.ones_like(insample_y),
            "futr_exog": (
                self.build_futr_exog(x, future) if self.future_channels else None
            ),
            "hist_exog": hist_exog,
            "stat_exog": self.build_stat_exog(x),
        }
        y_hat = self.nf(windows_batch)
        y_hat = self.nf.loss.domain_map(y_hat)
        if y_hat.ndim == 3 and y_hat.shape[-1] == 1:
            y_hat = y_hat.squeeze(-1)
        if y_hat.ndim != 2:
            raise ValueError(
                f"{self.arch} emitted {tuple(y_hat.shape)}; expected (B, H) after "
                "domain_map. Point losses only."
            )
        return y_hat
