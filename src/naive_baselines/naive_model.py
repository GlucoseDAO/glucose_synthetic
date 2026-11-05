"""Closed-form trend baselines behind the repo's ``(B, T, C)`` window contract.

These are the floor every learned model is measured against: no attention, no
representation, no covariates. The forecast is the last glucose value in the
window plus a damped extrapolation of its recent slope::

    pred[h] = last + bias + gain * slope * sum_{i=1..h+1} phi**i

``phi = 0`` collapses the sum to zero and leaves plain persistence; ``phi -> 1``
gives an undamped linear extrapolation. ``gain``, ``phi`` and ``bias`` are three
learnable scalars, so an untrained run (``--epochs 0``) reports the analytic
baseline and a trained run reports its tuned counterpart -- the two halves of
``ARCHITECTURE_IDEAS.md`` J1.

Windows arrive scaled and predictions are read back scaled, exactly as for
``SugarOneModel``: the caller's glucose scaler inverts the forecast. MinMax
scaling is affine, so level-plus-slope extrapolation in scaled space is the
same forecast as in mg/dL.

The window dataset forward-fills glucose, so "last observed" means the last row
of the window, which may be a carried-forward value. That is the same input
every other family sees, which is the point.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn

METHOD_PERSISTENCE: str = "persistence"
METHOD_LINEAR_TREND: str = "linear_trend"
METHOD_DAMPED_TREND: str = "damped_trend"
NAIVE_METHODS: tuple[str, ...] = (
    METHOD_PERSISTENCE,
    METHOD_LINEAR_TREND,
    METHOD_DAMPED_TREND,
)
DEFAULT_SLOPE_STEPS: int = 6

# gain, phi at initialisation. phi is stored as a logit; +6 is 0.9975, close
# enough to undamped that the difference is far below measurement noise, while
# keeping the parameter finite and trainable.
_METHOD_INIT: dict[str, tuple[float, float]] = {
    METHOD_PERSISTENCE: (0.0, 0.0),
    METHOD_LINEAR_TREND: (1.0, 6.0),
    METHOD_DAMPED_TREND: (1.0, math.log(0.8 / 0.2)),
}


def normalize_method(method: str) -> str:
    """Canonical method name, or a ValueError naming the known ones."""
    key = str(method).strip().lower().replace("-", "_")
    aliases = {"naive": METHOD_PERSISTENCE, "last": METHOD_PERSISTENCE,
               "linear": METHOD_LINEAR_TREND, "damped": METHOD_DAMPED_TREND}
    key = aliases.get(key, key)
    if key not in NAIVE_METHODS:
        raise ValueError(
            f"Unknown naive method {method!r}. Known: {', '.join(NAIVE_METHODS)}"
        )
    return key


class NaiveWindowModel(nn.Module):
    """Damped-trend extrapolation as ``(B, T, C) -> (B, H)``.

    Three scalar parameters, always present and always trainable: an optimizer
    over ``parameters()`` is never empty, so the shared training loop runs
    unmodified. Set ``--epochs 0`` for the untrained analytic baseline.
    """

    def __init__(
        self,
        *,
        method: str = METHOD_PERSISTENCE,
        input_steps: int,
        horizon: int,
        feature_names: Sequence[str],
        slope_steps: int = DEFAULT_SLOPE_STEPS,
    ) -> None:
        super().__init__()
        self.method = normalize_method(method)
        self.input_steps = int(input_steps)
        self.horizon = int(horizon)
        self.slope_steps = int(slope_steps)
        self.feature_names = tuple(str(f) for f in feature_names)
        if not self.feature_names:
            raise ValueError("feature_names must name at least the target channel")
        if self.horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {self.horizon}")
        if self.slope_steps < 2:
            raise ValueError(
                f"slope_steps must be >= 2 to define a slope, got {self.slope_steps}"
            )
        if self.slope_steps > self.input_steps:
            raise ValueError(
                f"slope_steps ({self.slope_steps}) exceeds the window "
                f"({self.input_steps} steps)"
            )

        gain_init, phi_logit_init = _METHOD_INIT[self.method]
        self.gain = nn.Parameter(torch.tensor(float(gain_init)))
        self.phi_raw = nn.Parameter(torch.tensor(float(phi_logit_init)))
        self.bias = nn.Parameter(torch.zeros(()))

        # Non-persistent: derived entirely from slope_steps/horizon, which
        # build_model reads from run metadata. Keeping them out of the
        # state_dict keeps the checkpoint to the three scalars that matter.
        t = torch.arange(self.slope_steps, dtype=torch.float32)
        t_centered = t - t.mean()
        self.register_buffer("_t_centered", t_centered, persistent=False)
        self.register_buffer(
            "_t_var", (t_centered * t_centered).sum(), persistent=False
        )
        self.register_buffer(
            "_steps_ahead",
            torch.arange(1, self.horizon + 1, dtype=torch.float32),
            persistent=False,
        )

    @property
    def phi(self) -> torch.Tensor:
        """Damping factor in (0, 1)."""
        return torch.sigmoid(self.phi_raw)

    def extra_repr(self) -> str:
        return (
            f"method={self.method}, input_steps={self.input_steps}, "
            f"horizon={self.horizon}, slope_steps={self.slope_steps}"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected (B, T, C) windows, got {tuple(x.shape)}")
        if x.shape[1] != self.input_steps:
            raise ValueError(
                f"Expected {self.input_steps} history steps, got {x.shape[1]}"
            )
        glucose = x[:, :, 0]
        last = glucose[:, -1:]

        recent = glucose[:, -self.slope_steps:]
        t_centered = self._t_centered.to(recent.dtype)
        # OLS slope per 5-minute step: cov(t, y) / var(t), the intercept term
        # cancelling because t is centred.
        slope = (recent * t_centered).sum(dim=1, keepdim=True) / self._t_var.to(
            recent.dtype
        )

        # sum_{i=1..h+1} phi**i, cumulative over the horizon.
        phi = self.phi.to(recent.dtype)
        damping = torch.cumsum(
            torch.pow(phi, self._steps_ahead.to(recent.dtype)), dim=0
        ).unsqueeze(0)

        return last + self.bias + self.gain * slope * damping
