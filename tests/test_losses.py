"""Unit tests for DTS-A hinge training loss."""
from __future__ import annotations

import pytest
import torch
from sklearn.preprocessing import MinMaxScaler

from common.losses import DtsAHingeLoss, TRAIN_LOSS_NAMES, build_train_loss, dts_zone_a_bounds


def test_dts_a_hinge_zero_inside_zone_a() -> None:
    ref = torch.tensor([100.0, 80.0, 180.0])
    low, high = dts_zone_a_bounds(ref)
    pred = (low + high) / 2.0
    loss = DtsAHingeLoss(last_step_only=False)(pred, ref)
    assert float(loss.item()) == pytest.approx(0.0)


def test_dts_a_hinge_positive_outside_zone_a() -> None:
    ref = torch.tensor([100.0])
    low, high = dts_zone_a_bounds(ref)
    pred_high = high + 20.0
    pred_low = low - 15.0
    loss_fn = DtsAHingeLoss(last_step_only=False)
    assert float(loss_fn(pred_high, ref).item()) == pytest.approx(20.0)
    assert float(loss_fn(pred_low, ref).item()) == pytest.approx(15.0)


def test_dts_a_hinge_last_step_only() -> None:
    ref = torch.tensor([[100.0, 100.0]])
    low, high = dts_zone_a_bounds(ref[:, -1])
    pred = torch.stack([high + 50.0, (low + high) / 2.0], dim=-1)
    loss = DtsAHingeLoss(last_step_only=True)(pred, ref)
    assert float(loss.item()) == pytest.approx(0.0)


def test_dts_a_hinge_inverse_minmax() -> None:
    scaler = MinMaxScaler().fit([[40.0], [240.0]])
    ref_mgdl = torch.tensor([[120.0]])
    pred_mgdl = torch.tensor([[120.0]])
    data_min = float(scaler.data_min_.ravel()[0])
    data_max = float(scaler.data_max_.ravel()[0])
    span = data_max - data_min
    ref_scaled = (ref_mgdl - data_min) / span
    pred_scaled = (pred_mgdl - data_min) / span
    loss = DtsAHingeLoss(
        data_min=data_min,
        data_max=data_max,
        last_step_only=False,
    )(pred_scaled, ref_scaled)
    assert float(loss.item()) == pytest.approx(0.0)


def test_build_train_loss_names() -> None:
    mse = build_train_loss("mse")
    dts = build_train_loss("dts-a")
    assert mse.__class__.__name__ == "MSELoss"
    assert isinstance(dts, DtsAHingeLoss)
    assert TRAIN_LOSS_NAMES == ("mse", "dts_a", "mard", "mae")
    with pytest.raises(ValueError, match="Unknown train loss"):
        build_train_loss("huber")


def test_relative_error_loss_equals_the_board_metric() -> None:
    """The objective must BE the score, not resemble it.

    Computed against `calculate_mard`, the same function that writes leaderboard
    rows, rather than against a reimplementation of the formula here.
    """
    import numpy as np

    from common.losses import RelativeErrorLoss
    from common.metrics import calculate_mard

    rng = np.random.default_rng(0)
    true = rng.uniform(70.0, 300.0, size=(64, 12)).astype(np.float32)
    pred = true + rng.normal(0.0, 20.0, size=true.shape).astype(np.float32)

    loss = RelativeErrorLoss()(torch.tensor(pred), torch.tensor(true))
    assert float(loss) * 100.0 == pytest.approx(calculate_mard(pred, true), abs=0.01)


def test_relative_error_penalises_a_low_miss_harder_than_a_high_one() -> None:
    """The whole reason to use it: MSE cannot tell these two apart.

    A 30 mg/dL miss at a true value of 60 is clinically and metrically far worse
    than the same miss at 300. Measured on the board, the <70 slice carries an
    eighth of the pooled MARD from 3% of rows.
    """
    from common.losses import RelativeErrorLoss

    rel = RelativeErrorLoss()
    low = rel(torch.tensor([[90.0]]), torch.tensor([[60.0]]))
    high = rel(torch.tensor([[330.0]]), torch.tensor([[300.0]]))
    import torch.nn as nn

    mse = nn.MSELoss()
    assert float(mse(torch.tensor([[90.0]]), torch.tensor([[60.0]]))) == pytest.approx(
        float(mse(torch.tensor([[330.0]]), torch.tensor([[300.0]])))
    ), "MSE should be blind to this difference -- that is the premise"
    assert float(low) == pytest.approx(5.0 * float(high), rel=1e-5)


def test_relative_error_is_scale_aware() -> None:
    """On MinMax-scaled inputs the denominator must be mg/dL, not [0, 1]."""
    from common.losses import RelativeErrorLoss

    data_min, data_max = 40.0, 400.0
    span = data_max - data_min
    true_mgdl = torch.tensor([[100.0, 200.0]])
    pred_mgdl = torch.tensor([[110.0, 220.0]])
    scaled = lambda t: (t - data_min) / span  # noqa: E731

    plain = RelativeErrorLoss()(pred_mgdl, true_mgdl)
    aware = RelativeErrorLoss(data_min=data_min, data_max=data_max)(
        scaled(pred_mgdl), scaled(true_mgdl)
    )
    assert float(aware) == pytest.approx(float(plain), rel=1e-5)
    naive = RelativeErrorLoss()(scaled(pred_mgdl), scaled(true_mgdl))
    assert float(naive) != pytest.approx(float(plain), rel=1e-3), (
        "computing a relative error on scaled values divides by the wrong "
        "denominator; the test exists because it looks like it works"
    )


def test_relative_error_clamps_rather_than_drops_small_references() -> None:
    from common.losses import MARD_MIN_REFERENCE_MGDL, RelativeErrorLoss

    rel = RelativeErrorLoss()
    tiny = rel(torch.tensor([[1.0]]), torch.tensor([[0.0]]))
    assert float(tiny) == pytest.approx(1.0 / MARD_MIN_REFERENCE_MGDL)
    assert torch.isfinite(tiny), "a zero reference must not produce inf"


def test_endpoint_index_for_minutes_matches_the_scored_index() -> None:
    """60 minutes is output index 11 on the 5-minute grid (METHODOLOGY §1.2)."""
    from common.losses import endpoint_index_for_minutes

    assert endpoint_index_for_minutes(60) == 11
    assert endpoint_index_for_minutes(120) == 23
    for bad in (0, -60, 7):
        with pytest.raises(ValueError):
            endpoint_index_for_minutes(bad)


def test_endpoint_loss_ignores_unscored_steps() -> None:
    """The reason the flag exists, as a number.

    With a 24-step head, an error parked at minute 120 dominates the averaged
    loss while contributing nothing to the board.
    """
    from common.losses import build_train_loss, endpoint_index_for_minutes

    idx = endpoint_index_for_minutes(60)
    pred = torch.zeros(2, 24)
    true = torch.zeros(2, 24)
    true[:, idx] = 10.0
    true[:, 23] = 1000.0

    averaged = float(build_train_loss("mse")(pred, true))
    endpoint = float(build_train_loss("mse", endpoint_index=idx)(pred, true))
    assert endpoint == pytest.approx(100.0)
    assert averaged > 400 * endpoint, "the unscored tail should dominate the average"


def test_endpoint_beyond_the_head_raises_rather_than_wrapping() -> None:
    """Asking for minute 120 from a 12-step head is a bug, not a clamp."""
    from common.losses import build_train_loss, endpoint_index_for_minutes

    loss = build_train_loss("mse", endpoint_index=endpoint_index_for_minutes(120))
    with pytest.raises(IndexError, match="does not reach"):
        loss(torch.zeros(2, 12), torch.zeros(2, 12))


def test_explicit_endpoint_supersedes_the_dts_last_step_heuristic() -> None:
    """DtsAHingeLoss's last_step_only takes index -1; combining would slice twice."""
    from common.losses import EndpointLoss, build_train_loss, endpoint_index_for_minutes

    built = build_train_loss("dts_a", endpoint_index=endpoint_index_for_minutes(60))
    assert isinstance(built, EndpointLoss)
    assert built.inner.last_step_only is False


def test_relative_error_is_correct_under_citras_identity_scalers() -> None:
    """The scale-aware path must also be right for a family that is already mg/dL.

    CITRAS normalises its own context and trains on raw mg/dL, so its spec
    installs identity scalers (data_min 0, data_max 1). `RelativeErrorLoss` then
    computes `v * (1 - 0) + 0`, which must leave the values alone. If that
    arithmetic were wrong the loss would still train and still look like a
    plausible number -- it would just not be MARD -- so it is pinned here rather
    than discovered after a 2.5-hour arm.
    """
    import numpy as np

    from citras.citras_spec import identity_scaler
    from common.losses import build_train_loss
    from common.metrics import calculate_mard

    loss = build_train_loss("mard", glucose_scaler=identity_scaler())
    rng = np.random.default_rng(1)
    true = rng.uniform(70.0, 300.0, size=(64, 24)).astype(np.float32)
    pred = (true + rng.normal(0.0, 20.0, size=true.shape)).astype(np.float32)

    got = float(loss(torch.tensor(pred), torch.tensor(true))) * 100.0
    assert got == pytest.approx(calculate_mard(pred, true), abs=0.02)
