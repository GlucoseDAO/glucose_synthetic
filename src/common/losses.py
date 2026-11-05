#!/usr/bin/env python3
"""Training losses, including a differentiable DTS-A hinge for MetaboNet."""
from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import MinMaxScaler

LOSS_MSE: str = "mse"
LOSS_DTS_A: str = "dts_a"
LOSS_MARD: str = "mard"
LOSS_MAE: str = "mae"
TRAIN_LOSS_NAMES: tuple[str, ...] = (LOSS_MSE, LOSS_DTS_A, LOSS_MARD, LOSS_MAE)
TrainLossName = Literal["mse", "dts_a", "mard", "mae"]

#: Smallest reference treated as a real measurement, mg/dL. A relative error
#: divides by the truth, so a near-zero reference would dominate the gradient;
#: CGM sensors do not report below ~40 and the board excludes ``true == 0`` from
#: MARD outright (METRICS.md). Clamping here is the training-side counterpart.
MARD_MIN_REFERENCE_MGDL: float = 40.0


def dts_zone_a_bounds(ref_mgdl: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """DTS zone-A lower/upper bounds in mg/dL (same piecewise lines as the metric)."""
    b_up = torch.where(
        ref_mgdl <= 50.0,
        torch.full_like(ref_mgdl, 60.0),
        (540.0 / 450.0) * (ref_mgdl - 50.0) + 60.0,
    )
    b_low = torch.where(
        ref_mgdl <= 62.5,
        torch.zeros_like(ref_mgdl),
        (430.0 / 537.5) * (ref_mgdl - 62.5) + 50.0,
    )
    return b_low, b_up


class DtsAHingeLoss(nn.Module):
    """Hinge penalty when a prediction leaves DTS zone A.

    Zone A is the competition DTS-A region. Loss is 0 inside the band and
    grows linearly outside it. Operate in mg/dL; pass MinMax ``data_min`` /
    ``data_max`` when the model still emits scaled glucose.
    """

    def __init__(
        self,
        *,
        data_min: float | None = None,
        data_max: float | None = None,
        last_step_only: bool = True,
    ) -> None:
        super().__init__()
        if (data_min is None) != (data_max is None):
            raise ValueError("data_min and data_max must be provided together")
        self.data_min = data_min
        self.data_max = data_max
        self.last_step_only = last_step_only

    def _to_mgdl(self, values: torch.Tensor) -> torch.Tensor:
        if self.data_min is None or self.data_max is None:
            return values
        span = self.data_max - self.data_min
        return values * span + self.data_min

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_mgdl = self._to_mgdl(pred)
        target_mgdl = self._to_mgdl(target)
        if self.last_step_only and pred_mgdl.ndim >= 2:
            pred_mgdl = pred_mgdl[..., -1]
            target_mgdl = target_mgdl[..., -1]
        b_low, b_up = dts_zone_a_bounds(target_mgdl)
        return (F.relu(pred_mgdl - b_up) + F.relu(b_low - pred_mgdl)).mean()


class RelativeErrorLoss(nn.Module):
    """Mean absolute *relative* error — the board's MARD, differentiably.

    Why this exists. The board ranks on MARD, and MSE is not a monotone proxy
    for it: MSE weights a 30 mg/dL miss identically at a true value of 300 and
    of 60, while MARD calls the second five times worse. Measured on
    ``NF-NHITS-mv1-s42`` (2026-09-14, full board): the ``<70`` slice is 3.13 % of
    rows and carries 2.22 of the 17.63 pooled MARD, at a **+41.6 mg/dL** bias.
    An MSE-trained model is behaving correctly *for MSE* when it regresses toward
    the mean there; it is the objective that disagrees with the score.

    Operates in mg/dL, so pass the glucose scaler for a MinMax-scaled family --
    a relative error computed on [0, 1] values divides by the wrong denominator
    and is not MARD at all. References below
    :data:`MARD_MIN_REFERENCE_MGDL` are clamped, not dropped: dropping them would
    silently change which rows the objective sees between batches.
    """

    def __init__(
        self,
        *,
        data_min: float | None = None,
        data_max: float | None = None,
        last_step_only: bool = False,
        min_reference: float = MARD_MIN_REFERENCE_MGDL,
    ) -> None:
        super().__init__()
        if (data_min is None) != (data_max is None):
            raise ValueError("data_min and data_max must be provided together")
        self.data_min = data_min
        self.data_max = data_max
        self.last_step_only = last_step_only
        self.min_reference = float(min_reference)

    def _to_mgdl(self, values: torch.Tensor) -> torch.Tensor:
        if self.data_min is None or self.data_max is None:
            return values
        return values * (self.data_max - self.data_min) + self.data_min

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_mgdl = self._to_mgdl(pred)
        target_mgdl = self._to_mgdl(target)
        if self.last_step_only and pred_mgdl.ndim >= 2:
            pred_mgdl = pred_mgdl[..., -1]
            target_mgdl = target_mgdl[..., -1]
        denom = target_mgdl.abs().clamp(min=self.min_reference)
        return ((pred_mgdl - target_mgdl).abs() / denom).mean()


class EndpointLoss(nn.Module):
    """Apply any loss at ONE horizon step instead of averaging over all of them.

    The board scores a single endpoint -- ``pred_60``, output index 11 on the
    5-minute grid -- while every shared loss averages the whole head. At
    ``--horizon 24`` that means half the gradient is spent on minute 120, which
    is not scored at all.

    This is the explicit-index form that
    :class:`DtsAHingeLoss`'s ``last_step_only`` only approximates: the hinge
    takes index ``-1``, which is minute 60 **only** when the head happens to be
    12 steps long. Relying on that coincidence is how a 24-step run silently
    optimises the wrong endpoint (METHODOLOGY §1.3).

    Averaging over all steps is not obviously worse -- the unscored steps act as
    a multi-task regulariser -- which is why this is a flag and not the default,
    and why wave 6 exists to measure it.
    """

    def __init__(self, inner: nn.Module, *, index: int) -> None:
        super().__init__()
        if index < 0:
            raise ValueError(f"endpoint index must be >= 0, got {index}")
        self.inner = inner
        self.index = int(index)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.ndim < 2:
            return self.inner(pred, target)
        horizon = pred.shape[-1]
        if self.index >= horizon:
            raise IndexError(
                f"endpoint index {self.index} is outside a {horizon}-step head; "
                f"the forecast does not reach that far"
            )
        sl = slice(self.index, self.index + 1)
        return self.inner(pred[..., sl], target[..., sl])


def endpoint_index_for_minutes(minutes: int, *, step_minutes: int = 5) -> int:
    """Output index for a horizon in minutes. 60 minutes -> index 11."""
    if minutes <= 0 or minutes % step_minutes:
        raise ValueError(
            f"horizon must be a positive multiple of {step_minutes} minutes, got {minutes}"
        )
    return minutes // step_minutes - 1


def _maybe_endpoint(inner: nn.Module, endpoint_index: int | None) -> nn.Module:
    """Wrap in :class:`EndpointLoss` when an index is given, else pass through."""
    return inner if endpoint_index is None else EndpointLoss(inner, index=endpoint_index)


def build_train_loss(
    name: str,
    *,
    glucose_scaler: MinMaxScaler | None = None,
    last_step_only: bool = True,
    endpoint_index: int | None = None,
) -> nn.Module:
    """Build a training loss by name. Unknown names raise ``ValueError``.

    ``endpoint_index`` restricts the loss to one horizon step -- see
    :class:`EndpointLoss`. ``None`` averages over the head, which is the
    historical behaviour and stays the default.
    """
    key = name.strip().lower().replace("-", "_")
    if key == LOSS_MSE:
        return _maybe_endpoint(nn.MSELoss(), endpoint_index)
    if key == LOSS_MAE:
        return _maybe_endpoint(nn.L1Loss(), endpoint_index)
    if key == LOSS_MARD:
        data_min: float | None = None
        data_max: float | None = None
        if glucose_scaler is not None:
            data_min = float(glucose_scaler.data_min_.ravel()[0])
            data_max = float(glucose_scaler.data_max_.ravel()[0])
        # Averaged over every horizon step, like MSE -- `last_step_only` here
        # would optimise one endpoint and is the separate C4 question.
        return _maybe_endpoint(
            RelativeErrorLoss(
                data_min=data_min, data_max=data_max, last_step_only=False,
            ),
            endpoint_index,
        )
    if key == LOSS_DTS_A:
        data_min: float | None = None
        data_max: float | None = None
        if glucose_scaler is not None:
            data_min = float(glucose_scaler.data_min_.ravel()[0])
            data_max = float(glucose_scaler.data_max_.ravel()[0])
        if endpoint_index is not None:
            # An explicit index supersedes the -1 heuristic; combining them would
            # slice twice and land on the wrong step.
            return _maybe_endpoint(
                DtsAHingeLoss(
                    data_min=data_min, data_max=data_max, last_step_only=False,
                ),
                endpoint_index,
            )
        return DtsAHingeLoss(
            data_min=data_min,
            data_max=data_max,
            last_step_only=last_step_only,
        )
    known = ", ".join(TRAIN_LOSS_NAMES)
    raise ValueError(f"Unknown train loss {name!r}. Choose from: {known}")
