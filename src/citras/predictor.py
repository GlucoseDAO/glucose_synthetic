"""Thin adapter from MetaboNet history windows to ``CitrasFM``.

CITRAS-FM is a 7.2 M-parameter covariate-informed foundation model whose native
single-pass horizon (``model.pred_len``) is 24 steps -- exactly the 24-step
decision this sprint already made -- so a 60/120-minute score needs no recursive
rollout and no horizon rounding.

**Insulin and carbohydrates go in as observed (past-only) covariates unless the
caller names announced-future channels, and naming none is the default.**
CITRAS-FM's ``known_cov`` argument spans ``[1, L+H]``. Filling it with *future
basal* really would hand the model a proxy for its own target, because on the
85.7 % of rows produced by an automated insulin delivery loop the controller
computes basal from future glucose — that caveat stands and is a statement about
one channel. It is not true of an announced meal, which is information the user
genuinely has before eating, and the competition permits conditioning on it
provided the submission declares it (the toolkit README names "planned insulin
doses or announced carbs"). So the route exists as of code item C13, it is off
unless ``future_channels`` names something, glucose may never be named, and the
row a run records must declare the same list in its ``future_cov`` column.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

import numpy as np

# 24 h of 5-minute samples: the same context every trunk model sees. CITRAS-FM's
# own ceiling is 1032 steps, so 288 leaves plenty of room.
CITRAS_CONTEXT_STEPS: int = 288
CITRAS_MAX_CONTEXT: int = 1032
# The model's native per-pass horizon; above this it rolls forward recursively.
CITRAS_PRED_LEN: int = 24
DEFAULT_CITRAS_MODEL: str = "hitachi-nlp/citras-fm"

def _default_revision() -> str:
    """Read the pinned sha from the shared weights manifest."""
    from common.fm.weights import find_spec

    revision = find_spec("citras-fm").revision
    if revision is None:  # pragma: no cover - manifest always pins this one
        raise ValueError("citras-fm has no pinned revision in common.fm.weights")
    return revision


# The pin lives in the weights manifest, not here: upstream's README advertises a
# ``ckpt-2026-06-26`` tag that the repository does not actually carry, and a
# revision nobody can resolve is worse than no default at all.
DEFAULT_CITRAS_REVISION: str = _default_revision()

# Channel 0 is glucose (the target); 1..3 are basal, bolus, carbs.
TARGET_CHANNEL: int = 0
COVARIATE_CHANNELS: tuple[int, ...] = (1, 2, 3)


class CitrasModelLike(Protocol):
    """The slice of ``CitrasFM`` this module uses.

    ``forecast_batch`` rather than ``forecast``: the latter is the single-series
    convenience wrapper, and scoring a live board one window at a time would
    waste the batching the model already supports.
    """

    def forecast_batch(
        self,
        target: Any,
        horizon: int,
        observed_cov: Any | None = ...,
        known_cov: Any | None = ...,
    ) -> tuple[Any, Any]: ...


def load_citras_model(
    model_id: str = DEFAULT_CITRAS_MODEL,
    *,
    device: str = "auto",
    revision: str | None = DEFAULT_CITRAS_REVISION,
    cache_dir: str | Path | None = None,
) -> CitrasModelLike:
    """Load pretrained CITRAS-FM weights (needs ``uv sync --group citras``)."""
    # Upstream ships the module ``citras_fm``; our package is ``citras`` so the
    # two never shadow each other.
    try:
        from citras_fm import CitrasFM
    except ImportError as exc:  # pragma: no cover - depends on optional group
        raise ImportError(
            "citras-fm is not installed. Run `uv sync --group citras`."
        ) from exc

    from common.evaluation.device import resolve_torch_device

    # ``from_pretrained`` takes no device argument (verified against the
    # installed package): it is a PyTorchModelHubMixin, so the move happens
    # afterwards like any other nn.Module.
    kwargs: dict[str, Any] = {}
    # A fine-tuned checkpoint is a local directory, and a revision is
    # meaningless for one -- passing an empty string sent it to the Hub, which
    # then rejected the path as a malformed repo id.
    is_local = Path(model_id).is_dir()
    if revision and not is_local:
        kwargs["revision"] = revision
    if cache_dir is not None:
        kwargs["cache_dir"] = str(cache_dir)
    model = CitrasFM.from_pretrained(model_id, **kwargs)
    return model.to(resolve_torch_device(device)).eval()


def download_citras_weights(
    model_id: str = DEFAULT_CITRAS_MODEL,
    *,
    revision: str | None = DEFAULT_CITRAS_REVISION,
    cache_dir: str | Path | None = None,
) -> tuple[Path, str]:
    """Fetch weights into the cache without loading them; return (path, sha).

    Stage-0 use: fill a shared ``HF_HOME`` from a node that has internet, then
    record the resolved sha so every later run pins it.
    """
    from common.fm.weights import download_weights

    return download_weights(model_id, revision=revision, cache_dir=cache_dir)


class CitrasPredictor:
    """Turns ``(n, steps, C)`` mg/dL windows into per-step median forecasts.

    With ``covariates=False`` this is the glucose-only arm, directly comparable
    to the Chronos-2 zero-shot row. With ``covariates=True`` basal, bolus and
    carbohydrates ride along as past-only observed covariates; the difference
    between the two runs is the entire reason to carry this model.
    """

    def __init__(
        self,
        model: CitrasModelLike,
        *,
        horizon_steps: int,
        batch_size: int = 256,
        context_steps: int = CITRAS_CONTEXT_STEPS,
        covariates: bool = False,
        future_channels: tuple[int, ...] = (),
    ) -> None:
        if horizon_steps < 1:
            raise ValueError(f"horizon_steps must be >= 1, got {horizon_steps}")
        if context_steps > CITRAS_MAX_CONTEXT:
            raise ValueError(
                f"context_steps {context_steps} exceeds CITRAS-FM's maximum "
                f"{CITRAS_MAX_CONTEXT}"
            )
        if TARGET_CHANNEL in tuple(int(c) for c in future_channels):
            raise ValueError(
                f"future_channels may not contain the target channel "
                f"{TARGET_CHANNEL}: that is the glucose value being forecast"
            )
        self.model = model
        self.horizon_steps = int(horizon_steps)
        self.batch_size = int(batch_size)
        self.context_steps = int(context_steps)
        self.covariates = bool(covariates)
        self.future_channels = tuple(int(c) for c in future_channels)

    def predict_mgdl(
        self, x_raw: np.ndarray, future_raw: np.ndarray | None = None
    ) -> np.ndarray:
        """Median forecasts for ``(n, steps, C)`` windows.

        ``future_raw`` is the announced-future block, ``(n, horizon, C)`` in the
        same channel layout as ``x_raw``, and it is read only for the channels in
        ``future_channels``. It may be ``None`` — an arm with no announced-future
        channels ignores it entirely, and an arm that has them but was handed
        nothing sends an all-NaN horizon, which CITRAS reads as missing rather
        than as zero. **Zero would be a lie**: zero carbohydrates is a positive
        claim that the user will not eat, and NaN is the absence of a claim.
        """
        if x_raw.ndim != 3:
            raise ValueError(f"Expected (n, steps, channels), got {x_raw.shape}")
        n = int(x_raw.shape[0])
        if n == 0:
            return np.zeros((0, self.horizon_steps), dtype=np.float64)
        if self.covariates and x_raw.shape[2] <= max(COVARIATE_CHANNELS):
            raise ValueError(
                f"Covariate arm needs at least {max(COVARIATE_CHANNELS) + 1} channels, "
                f"got {x_raw.shape[2]}"
            )
        if self.future_channels and x_raw.shape[2] <= max(self.future_channels):
            raise ValueError(
                f"Announced-future channels {self.future_channels} need at least "
                f"{max(self.future_channels) + 1} channels, got {x_raw.shape[2]}"
            )
        if future_raw is not None:
            if future_raw.ndim != 3:
                raise ValueError(
                    f"Expected (n, horizon, channels) future, got {future_raw.shape}"
                )
            if future_raw.shape[0] != n:
                raise ValueError(
                    f"future has {future_raw.shape[0]} rows for {n} windows"
                )
            if future_raw.shape[1] != self.horizon_steps:
                raise ValueError(
                    f"future spans {future_raw.shape[1]} steps, "
                    f"horizon is {self.horizon_steps}"
                )

        window = x_raw[:, -self.context_steps :, :]
        target = np.ascontiguousarray(window[:, :, TARGET_CHANNEL], dtype=np.float32)
        observed = (
            np.ascontiguousarray(
                window[:, :, list(COVARIATE_CHANNELS)], dtype=np.float32
            )
            if self.covariates
            else None
        )
        known = self._known_block(window, future_raw)

        out = np.empty((n, self.horizon_steps), dtype=np.float64)
        for start in range(0, n, self.batch_size):
            stop = min(start + self.batch_size, n)
            # forecast_batch is the tensor-in/tensor-out entry point:
            # target (B, L, Ct), observed_cov (B, L, Co), median (B, H, Ct).
            median, _quantiles = self.model.forecast_batch(
                self._to_tensor(target[start:stop, :, None]),
                self.horizon_steps,
                observed_cov=(
                    None if observed is None else self._to_tensor(observed[start:stop])
                ),
                known_cov=(
                    None if known is None else self._to_tensor(known[start:stop])
                ),
            )
            arr = np.asarray(
                median.detach().cpu() if hasattr(median, "detach") else median,
                dtype=np.float64,
            )
            if arr.ndim == 3:  # (batch, horizon, target channels)
                arr = arr[:, :, 0]
            if arr.shape[0] != stop - start:
                raise ValueError(
                    f"CITRAS-FM returned {arr.shape[0]} rows for {stop - start} windows"
                )
            if arr.shape[1] < self.horizon_steps:
                raise ValueError(
                    f"CITRAS-FM emitted {arr.shape[1]} steps; "
                    f"{self.horizon_steps} requested"
                )
            out[start:stop] = arr[:, : self.horizon_steps]
        return out

    def _known_block(
        self, window: np.ndarray, future_raw: np.ndarray | None
    ) -> np.ndarray | None:
        """``(n, L + H, F)`` for ``known_cov``, or ``None`` on a past-only arm.

        ``None`` is what keeps a past-only arm bit-identical to every row already
        recorded: the model then builds its own width-0 placeholder, exactly as
        it did when no code here could reach this argument.
        """
        if not self.future_channels:
            return None
        channels = list(self.future_channels)
        past = np.ascontiguousarray(window[:, :, channels], dtype=np.float32)
        if future_raw is None:
            ahead = np.full(
                (past.shape[0], self.horizon_steps, len(channels)),
                np.nan,
                dtype=np.float32,
            )
        else:
            ahead = np.ascontiguousarray(
                future_raw[:, :, channels], dtype=np.float32
            )
        return np.concatenate([past, ahead], axis=1)

    def _to_tensor(self, values: np.ndarray):
        """Match the model's device without importing torch at module scope."""
        import torch

        tensor = torch.as_tensor(np.ascontiguousarray(values, dtype=np.float32))
        device = getattr(self.model, "device", None)
        if device is None:
            parameters = getattr(self.model, "parameters", None)
            if callable(parameters):
                first = next(iter(parameters()), None)
                device = None if first is None else first.device
        return tensor if device is None else tensor.to(device)
