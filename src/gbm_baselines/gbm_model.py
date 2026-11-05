"""Direct multi-horizon LightGBM behind the repo's ``(B, T, C)`` window contract.

One booster per forecast step, each trained on the same window the neural
families see, reduced to tabular features by :mod:`gbm_baselines.features`.
Direct rather than recursive: step ``h`` is fitted against the true value at
``h``, so no forecast is ever fed back as an input and nothing compounds.

**Targets are deltas, not levels.** A tree ensemble predicts a piecewise
constant and cannot extrapolate past the levels it saw in training, so fitting
absolute glucose spends the whole model on encoding the current level and still
loses to persistence. Each booster is fitted on ``y[h] - glucose_last`` and the
last observed value is added back at predict time, which leaves the trees to
model the only part that is actually learnable: the change. Set
``predict_delta=False`` to fit levels directly and see the difference.

**Why not mlforecast.** Its value is lag construction and recursion from a long
frame, and both are exactly what must not vary here: it would recompute lags at
its own cutoffs and produce a different origin set from ``SugarOneWindowDataset``.
A GBM number is only worth reading beside a SugarOne number if both saw the same
windows, so the features are built from those windows directly and LightGBM is
used on its own.

**On the checkpoint.** A booster is not a tensor, but the rest of the repo
identifies a model by its ``state_dict`` and loads it under
``torch.load(weights_only=True)``. So the ensemble is serialised to LightGBM's
own text format and carried as one ``uint8`` buffer. That keeps a single
integration contract -- ``metabonet submit``, ``score``, ``analyze`` and family
detection all work unchanged -- at the cost of this one deliberate oddity.
``load_state_dict`` is strict about shape, so ``meta["gbm_blob_bytes"]`` records
the size and ``build_model`` allocates a matching buffer before the load.
"""
from __future__ import annotations

import inspect
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from common.cpu import default_worker_threads
from gbm_baselines.features import build_features, feature_names as tabular_feature_names

_BOOSTER_SEPARATOR: str = "\n@@GBM-HORIZON@@\n"

DEFAULT_GBM_PARAMS: dict[str, Any] = {
    "objective": "l1",
    "n_estimators": 400,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 100,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "verbose": -1,
    # LightGBM's own default is every core, which hard-locks this machine.
    "n_jobs": default_worker_threads(),
}


class GBMWindowModel(nn.Module):
    """Wrap one booster per horizon step as ``(B, T, C) -> (B, H)``.

    Inputs and outputs are in scaled space, exactly like ``SugarOneModel``:
    the caller's glucose scaler inverts the forecast.
    """

    def __init__(
        self,
        *,
        input_steps: int,
        horizon: int,
        feature_names: Sequence[str],
        gbm_params: dict[str, Any] | None = None,
        blob_bytes: int = 0,
        predict_delta: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.input_steps = int(input_steps)
        self.horizon = int(horizon)
        self.feature_names = tuple(str(f) for f in feature_names)
        self.seed = int(seed)
        self.predict_delta = bool(predict_delta)
        self.gbm_params = {**DEFAULT_GBM_PARAMS, **(gbm_params or {})}
        self.tabular_names = tuple(tabular_feature_names(self.input_steps))
        if self.horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {self.horizon}")
        self._boosters: list[Any] | None = None
        self.register_buffer(
            "model_blob", torch.zeros(int(blob_bytes), dtype=torch.uint8)
        )

    # ------------------------------------------------------------------ fit
    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        *,
        eval_set: tuple[np.ndarray, np.ndarray] | None = None,
        echo=None,
    ) -> "GBMWindowModel":
        """Fit one booster per horizon step on ``(N, T, C)`` windows.

        ``y`` is ``(N, H)`` scaled glucose, as the window dataset emits it.
        """
        import lightgbm as lgb

        if y.ndim != 2 or y.shape[1] != self.horizon:
            raise ValueError(
                f"Expected targets of shape (N, {self.horizon}), got {y.shape}"
            )
        features = build_features(x)
        targets = self._to_targets(x, y)
        eval_features = None
        if eval_set is not None:
            eval_features = (
                build_features(eval_set[0]),
                self._to_targets(eval_set[0], eval_set[1]),
            )

        # LightGBM 4.7 renamed fit's validation arguments; 4.5/4.6 only have
        # the old ones. Ask the installed signature rather than pinning either.
        fit_params = inspect.signature(lgb.LGBMRegressor.fit).parameters
        split_eval_args = "eval_X" in fit_params

        boosters: list[Any] = []
        for step in range(self.horizon):
            model = lgb.LGBMRegressor(random_state=self.seed, **self.gbm_params)
            kwargs: dict[str, Any] = {}
            if eval_features is not None:
                # Contiguous copies: a strided column view doubles LightGBM's
                # peak memory, and these matrices are already the tall part.
                eval_y = np.ascontiguousarray(eval_features[1][:, step])
                if split_eval_args:
                    kwargs["eval_X"] = eval_features[0]
                    kwargs["eval_y"] = eval_y
                else:
                    kwargs["eval_set"] = [(eval_features[0], eval_y)]
                kwargs["callbacks"] = [lgb.early_stopping(50, verbose=False)]
            model.fit(features, np.ascontiguousarray(targets[:, step]), **kwargs)
            boosters.append(model.booster_)
            if echo is not None:
                echo(
                    f"  step {step + 1}/{self.horizon} "
                    f"({(step + 1) * 5} min): {model.booster_.num_trees()} trees"
                )
        self._boosters = boosters
        self._store_blob()
        return self

    @staticmethod
    def _anchor(x: np.ndarray) -> np.ndarray:
        """Last observed (scaled) glucose, the level each delta is measured from."""
        return x[:, -1, 0].astype(np.float32)

    def _to_targets(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        if not self.predict_delta:
            return np.asarray(y, dtype=np.float32)
        return np.asarray(y, dtype=np.float32) - self._anchor(x)[:, None]

    # ------------------------------------------------------- serialisation
    def _store_blob(self) -> None:
        if self._boosters is None:
            raise RuntimeError("Nothing to serialise: the model is not fitted")
        text = _BOOSTER_SEPARATOR.join(b.model_to_string() for b in self._boosters)
        raw = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)
        self.model_blob = torch.from_numpy(raw.copy())

    def _load_blob(self) -> list[Any]:
        import lightgbm as lgb

        if self.model_blob.numel() == 0:
            raise RuntimeError(
                "GBMWindowModel has no fitted boosters. Train one with "
                "`glucose metabonet train --model gbm`, or load a checkpoint "
                "whose run metadata carries gbm_blob_bytes."
            )
        text = bytes(self.model_blob.cpu().numpy()).decode("utf-8")
        return [
            lgb.Booster(model_str=chunk)
            for chunk in text.split(_BOOSTER_SEPARATOR)
        ]

    @property
    def boosters(self) -> list[Any]:
        if self._boosters is None:
            self._boosters = self._load_blob()
        return self._boosters

    @property
    def n_trees(self) -> int:
        return sum(b.num_trees() for b in self.boosters)

    # -------------------------------------------------------------- predict
    def predict_numpy(self, x: np.ndarray) -> np.ndarray:
        features = build_features(x)
        boosters = self.boosters
        if len(boosters) != self.horizon:
            raise ValueError(
                f"Checkpoint holds {len(boosters)} boosters but the model is "
                f"configured for {self.horizon} horizon steps"
            )
        out = np.empty((features.shape[0], self.horizon), dtype=np.float32)
        for step, booster in enumerate(boosters):
            out[:, step] = booster.predict(features)
        if self.predict_delta:
            out += self._anchor(x)[:, None]
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected (B, T, C) windows, got {tuple(x.shape)}")
        if x.shape[1] != self.input_steps:
            raise ValueError(
                f"Expected {self.input_steps} history steps, got {x.shape[1]}"
            )
        preds = self.predict_numpy(x.detach().float().cpu().numpy())
        return torch.from_numpy(preds).to(x.device)
