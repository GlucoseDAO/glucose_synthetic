"""CITRAS-FM fine-tuning helpers.

The loop itself needs the real checkpoint, so these cover the two pieces that
decide whether the loop is *correct*: that windows reach the model as raw mg/dL,
and that the known-future channel stays empty.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from citras.finetune import _batch_to_inputs, identity_scalers
from common.data.columns import SUGAR_ONE_CHANNELS


def test_identity_scalers_leave_mgdl_untouched() -> None:
    """CITRAS-FM normalises its own context, so scaling here would be a bug."""
    scalers = identity_scalers(SUGAR_ONE_CHANNELS)
    assert set(scalers) == set(SUGAR_ONE_CHANNELS)
    values = np.array([[40.0], [120.0], [400.0]])
    for channel, scaler in scalers.items():
        out = scaler.transform(values)
        assert out.ravel().tolist() == pytest.approx([40.0, 120.0, 400.0]), channel


def _xy(batch: int = 3, steps: int = 8, horizon: int = 4):
    x = torch.zeros(batch, steps, 4)
    x[:, :, 0] = torch.arange(steps, dtype=torch.float32) + 100.0
    x[:, :, 1] = 0.8
    x[:, :, 2] = 2.0
    x[:, :, 3] = 30.0
    y = torch.arange(horizon, dtype=torch.float32).repeat(batch, 1) + 200.0
    return x, y


def test_batch_to_inputs_glucose_only() -> None:
    x, y = _xy()
    target, past_feat, feat, gt = _batch_to_inputs(
        x, y, covariates=False, horizon=4, device=torch.device("cpu")
    )
    assert target.shape == (3, 8, 1)
    assert past_feat.shape == (3, 8, 0)  # no covariates
    assert feat.shape == (3, 12, 0)  # known-future always empty
    assert gt.shape == (3, 4, 1)
    # raw mg/dL, not scaled
    assert target[0, -1, 0].item() == pytest.approx(107.0)
    assert gt[0, 0, 0].item() == pytest.approx(200.0)


def test_batch_to_inputs_covariate_arm() -> None:
    x, y = _xy()
    _target, past_feat, feat, _gt = _batch_to_inputs(
        x, y, covariates=True, horizon=4, device=torch.device("cpu")
    )
    assert past_feat.shape == (3, 8, 3)  # basal, bolus, carbs
    assert past_feat[0, 0].tolist() == pytest.approx([0.8, 2.0, 30.0])
    # known-future stays empty even in the covariate arm: no treatment leakage
    assert feat.shape == (3, 12, 0)


def test_known_future_is_empty_for_every_horizon() -> None:
    """The leak would appear as a non-zero last dimension on ``feat``."""
    x, y = _xy(horizon=12)
    for horizon in (1, 6, 12):
        _t, _p, feat, gt = _batch_to_inputs(
            x, y, covariates=True, horizon=horizon, device=torch.device("cpu")
        )
        assert feat.shape[-1] == 0
        assert feat.shape[1] == x.shape[1] + horizon
        assert gt.shape[1] == horizon


def test_mard_matches_its_definition() -> None:
    from citras.finetune import mard

    pred = np.array([110.0, 90.0])
    true = np.array([100.0, 100.0])
    # |110-100|/100 = 10%, |90-100|/100 = 10%
    assert mard(pred, true) == pytest.approx(10.0)


def test_mard_ignores_nonpositive_and_nonfinite_truth() -> None:
    from citras.finetune import mard

    pred = np.array([110.0, 999.0, 999.0, 999.0])
    true = np.array([100.0, 0.0, np.nan, -5.0])
    assert mard(pred, true) == pytest.approx(10.0)
    assert np.isnan(mard(np.array([1.0]), np.array([np.nan])))


def test_evaluate_reports_mard_at_both_endpoints() -> None:
    """Quantile loss falling is not the same claim as MARD falling."""
    import torch
    from citras.finetune import evaluate

    horizon = 24
    quantiles = [0.1, 0.5, 0.9]

    class FakeModel:
        training = False
        def __init__(self): self.quantiles = quantiles
        def train(self, mode=True): self.training = mode
        def eval(self): self.training = False
        def __call__(self, target, past_feat, feat):
            b = target.shape[0]
            # predict the last context value, flat across the horizon
            flat = target[:, -1:, :].expand(b, horizon, 1)
            pred = flat.unsqueeze(-1).expand(b, horizon, 1, len(quantiles))
            return None, pred.contiguous()

    x = torch.zeros(4, 8, 4); x[:, :, 0] = 100.0
    y = torch.full((4, horizon), 110.0)
    loader = [(x, y)]
    out = evaluate(
        FakeModel(), loader, covariates=False, horizon=horizon,
        device=torch.device("cpu"),
        quantile_loss=lambda p, t, q: torch.tensor(0.5),
        use_amp=False,
    )
    assert "mard_60" in out and "mard_120" in out
    # predicting 100 when truth is 110 is |100-110|/110 = 9.09%
    assert out["mard_60"] == pytest.approx(9.0909, abs=1e-3)
    assert out["windows"] == 4
