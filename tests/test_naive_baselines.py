"""Naive-baseline family: forecast identities, window contract, registry wiring."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from common.model_spec import detect_family_kind, get_family_spec
from naive_baselines.naive_model import (
    METHOD_DAMPED_TREND,
    METHOD_LINEAR_TREND,
    METHOD_PERSISTENCE,
    NaiveWindowModel,
    normalize_method,
)

FEATURES = ("glucose", "basal", "bolus", "carbs")


def _model(method: str = METHOD_PERSISTENCE, *, input_steps: int = 32, horizon: int = 6,
           slope_steps: int = 6) -> NaiveWindowModel:
    return NaiveWindowModel(
        method=method,
        input_steps=input_steps,
        horizon=horizon,
        feature_names=FEATURES,
        slope_steps=slope_steps,
    )


def test_forward_maps_windows_to_horizon():
    out = _model()(torch.randn(5, 32, 4))
    assert out.shape == (5, 6)
    assert torch.isfinite(out).all()


def test_persistence_repeats_the_last_glucose_value():
    model = _model(METHOD_PERSISTENCE).eval()
    x = torch.randn(4, 32, 4)
    with torch.no_grad():
        out = model(x)
    expected = x[:, -1, 0].unsqueeze(1).expand(-1, 6)
    assert torch.allclose(out, expected, atol=1e-6)


def test_linear_trend_extrapolates_a_ramp():
    """On a perfectly linear ramp, undamped extrapolation continues it."""
    model = _model(METHOD_LINEAR_TREND).eval()
    ramp = torch.arange(32, dtype=torch.float32) * 0.25
    x = torch.zeros(1, 32, 4)
    x[0, :, 0] = ramp
    with torch.no_grad():
        out = model(x)
    expected = ramp[-1] + 0.25 * torch.arange(1, 7, dtype=torch.float32)
    # phi is 0.9975, not exactly 1, so allow the cumulative damping shortfall.
    assert torch.allclose(out[0], expected, atol=2e-2)


def test_damped_trend_falls_short_of_the_undamped_line():
    ramp = torch.arange(32, dtype=torch.float32) * 0.25
    x = torch.zeros(1, 32, 4)
    x[0, :, 0] = ramp
    with torch.no_grad():
        damped = _model(METHOD_DAMPED_TREND).eval()(x)
        linear = _model(METHOD_LINEAR_TREND).eval()(x)
    assert (damped[0] < linear[0]).all()
    assert (damped[0] > ramp[-1]).all()


def test_flat_history_forecasts_flat_under_every_method():
    x = torch.zeros(2, 32, 4)
    x[:, :, 0] = 7.5
    for method in (METHOD_PERSISTENCE, METHOD_LINEAR_TREND, METHOD_DAMPED_TREND):
        with torch.no_grad():
            out = _model(method).eval()(x)
        assert torch.allclose(out, torch.full_like(out, 7.5), atol=1e-5)


def test_covariates_are_ignored_by_construction():
    model = _model(METHOD_DAMPED_TREND).eval()
    x = torch.randn(3, 32, 4)
    bumped = x.clone()
    bumped[:, :, 1:] += 5.0
    with torch.no_grad():
        assert torch.allclose(model(x), model(bumped))


def test_parameters_are_trainable_and_never_empty():
    """The shared loop builds AdamW over parameters(); an empty list would raise."""
    model = _model(METHOD_DAMPED_TREND)
    params = list(model.parameters())
    assert len(params) == 3
    assert all(p.requires_grad for p in params)
    torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss = model(torch.randn(2, 32, 4)).pow(2).mean()
    loss.backward()
    assert all(p.grad is not None for p in params)


def test_wrong_history_length_is_rejected():
    with pytest.raises(ValueError, match="history steps"):
        _model()(torch.randn(2, 16, 4))


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError, match="Unknown naive method"):
        normalize_method("arima")
    with pytest.raises(ValueError, match="slope_steps must be >= 2"):
        _model(slope_steps=1)
    with pytest.raises(ValueError, match="exceeds the window"):
        _model(input_steps=4, slope_steps=6)


def test_method_aliases_resolve():
    assert normalize_method("Damped-Trend") == METHOD_DAMPED_TREND
    assert normalize_method("last") == METHOD_PERSISTENCE


def test_spec_builds_from_meta_and_round_trips_a_checkpoint():
    spec = get_family_spec("naive")
    meta = {
        "model_type": "naive",
        "naive_method": METHOD_DAMPED_TREND,
        "naive_slope_steps": 8,
        "input_steps": 32,
        "horizon": 6,
    }
    model = spec.build_model(meta, torch.device("cpu"))
    state = model.state_dict()
    # Buffers are non-persistent: three scalars and nothing else.
    assert set(state) == {"gain", "phi_raw", "bias"}
    rebuilt = spec.build_model(meta, torch.device("cpu"))
    rebuilt.load_state_dict(state)
    x = torch.randn(2, 32, 4)
    with torch.no_grad():
        assert torch.allclose(model(x), rebuilt(x))


def test_checkpoint_is_detected_as_the_naive_family():
    spec = get_family_spec("naive")
    model = spec.build_model({"input_steps": 32, "horizon": 6}, torch.device("cpu"))
    assert detect_family_kind({}, model.state_dict()) == "naive"
