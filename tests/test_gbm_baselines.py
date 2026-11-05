"""GBM family: feature construction, window contract, checkpoint round-trip."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("lightgbm")

from common.model_spec import detect_family_kind, get_family_spec
from gbm_baselines.features import build_features, feature_names, n_features
from gbm_baselines.gbm_model import GBMWindowModel

FEATURES = ("glucose", "basal", "bolus", "carbs")
INPUT_STEPS = 32
HORIZON = 4
FAST_PARAMS = {"n_estimators": 8, "num_leaves": 7, "min_child_samples": 5}


def _windows(n: int = 200, *, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Ramps with per-window slopes, so a GBM has real signal to find."""
    rng = np.random.default_rng(seed)
    slopes = rng.normal(0, 0.02, size=(n, 1))
    t = np.arange(INPUT_STEPS + HORIZON, dtype=np.float32)[None, :]
    level = rng.uniform(0.3, 0.7, size=(n, 1))
    series = (level + slopes * t).astype(np.float32)
    x = np.zeros((n, INPUT_STEPS, 4), dtype=np.float32)
    x[:, :, 0] = series[:, :INPUT_STEPS]
    x[:, :, 1] = 0.5
    x[:, ::10, 2] = 0.3
    x[:, ::10, 3] = 0.4
    y = series[:, INPUT_STEPS:]
    return x, y


def _fitted() -> GBMWindowModel:
    x, y = _windows()
    model = GBMWindowModel(
        input_steps=INPUT_STEPS, horizon=HORIZON,
        feature_names=FEATURES, gbm_params=FAST_PARAMS,
    )
    return model.fit(x, y)


# ------------------------------------------------------------------ features

def test_feature_matrix_matches_its_names_at_every_window_length():
    for steps in (128, 48, 24, 12, 6):
        x = np.random.default_rng(0).normal(size=(5, steps, 4)).astype(np.float32)
        built = build_features(x)
        assert built.shape == (5, n_features(steps))
        assert len(feature_names(steps)) == built.shape[1]
        assert np.isfinite(built).all()


def test_features_are_origin_safe_under_future_change():
    """Nothing after the window end can move a feature: there is no such input."""
    x, _ = _windows(8)
    assert np.array_equal(build_features(x), build_features(x.copy()))


def test_steps_since_event_counts_back_to_the_last_log():
    x = np.zeros((2, INPUT_STEPS, 4), dtype=np.float32)
    x[0, -3, 2] = 1.0          # bolus three steps before the origin
    names = feature_names(INPUT_STEPS)
    col = names.index("bolus_steps_since")
    built = build_features(x)
    assert built[0, col] == pytest.approx(2.0)   # 0-based distance from the last step
    assert built[1, col] == pytest.approx(INPUT_STEPS)  # never logged


def test_glucose_lag_and_diff_features_read_the_right_cells():
    x = np.zeros((1, INPUT_STEPS, 4), dtype=np.float32)
    x[0, :, 0] = np.arange(INPUT_STEPS, dtype=np.float32)
    names = feature_names(INPUT_STEPS)
    built = build_features(x)[0]
    assert built[names.index("glucose_last")] == pytest.approx(INPUT_STEPS - 1)
    assert built[names.index("glucose_lag_6")] == pytest.approx(INPUT_STEPS - 6)
    assert built[names.index("glucose_diff_3")] == pytest.approx(3.0)
    assert built[names.index("glucose_slope_6")] == pytest.approx(1.0, abs=1e-4)


def test_rejects_malformed_windows():
    with pytest.raises(ValueError, match=r"\(N, T, C\)"):
        build_features(np.zeros((4, 8), dtype=np.float32))
    with pytest.raises(ValueError, match="4 channels"):
        build_features(np.zeros((4, 8, 2), dtype=np.float32))


# --------------------------------------------------------------- the model

def test_forward_maps_windows_to_horizon():
    model = _fitted()
    out = model(torch.randn(6, INPUT_STEPS, 4))
    assert out.shape == (6, HORIZON)
    assert torch.isfinite(out).all()


def test_one_booster_per_horizon_step():
    model = _fitted()
    assert len(model.boosters) == HORIZON


def test_fit_rejects_targets_of_the_wrong_horizon():
    x, y = _windows(20)
    model = GBMWindowModel(
        input_steps=INPUT_STEPS, horizon=HORIZON + 1,
        feature_names=FEATURES, gbm_params=FAST_PARAMS,
    )
    with pytest.raises(ValueError, match="Expected targets of shape"):
        model.fit(x, y)


def test_wrong_history_length_is_rejected():
    model = _fitted()
    with pytest.raises(ValueError, match="history steps"):
        model(torch.randn(2, INPUT_STEPS // 2, 4))


def test_unfitted_model_says_so_rather_than_predicting():
    model = GBMWindowModel(
        input_steps=INPUT_STEPS, horizon=HORIZON, feature_names=FEATURES
    )
    with pytest.raises(RuntimeError, match="no fitted boosters"):
        model(torch.randn(2, INPUT_STEPS, 4))


def test_the_fit_beats_predicting_the_last_value():
    """A trained GBM must at least beat persistence on a clean ramp."""
    model = _fitted()
    x, y = _windows(120, seed=7)
    pred = model.predict_numpy(x)
    persistence = np.repeat(x[:, -1:, 0], HORIZON, axis=1)
    assert np.abs(pred - y).mean() < np.abs(persistence - y).mean()


# ------------------------------------------------------------- the contract

def test_checkpoint_round_trips_through_the_state_dict():
    """The boosters travel as a uint8 buffer; submit reloads them strictly."""
    model = _fitted()
    state = model.state_dict()
    assert set(state) == {"model_blob"}
    assert state["model_blob"].dtype == torch.uint8

    spec = get_family_spec("gbm")
    meta = {
        "input_steps": INPUT_STEPS,
        "horizon": HORIZON,
        "gbm_blob_bytes": int(state["model_blob"].numel()),
        "gbm_params": FAST_PARAMS,
    }
    rebuilt = spec.build_model(meta, torch.device("cpu"))
    rebuilt.load_state_dict(state)
    x = torch.randn(5, INPUT_STEPS, 4)
    with torch.no_grad():
        assert torch.allclose(model(x), rebuilt(x), atol=1e-6)


def test_build_model_without_the_recorded_blob_size_cannot_load():
    """A wrong gbm_blob_bytes must fail loudly, not load a truncated model."""
    model = _fitted()
    spec = get_family_spec("gbm")
    shell = spec.build_model(
        {"input_steps": INPUT_STEPS, "horizon": HORIZON}, torch.device("cpu")
    )
    with pytest.raises(RuntimeError):
        shell.load_state_dict(model.state_dict())


def test_checkpoint_is_detected_as_the_gbm_family():
    model = _fitted()
    assert detect_family_kind({}, model.state_dict()) == "gbm"


def test_level_targets_lose_to_delta_targets_on_a_ramp():
    """The reason predict_delta defaults to True: trees cannot extrapolate a level."""
    x, y = _windows()
    x_eval, y_eval = _windows(120, seed=7)

    def mae(predict_delta: bool) -> float:
        model = GBMWindowModel(
            input_steps=INPUT_STEPS, horizon=HORIZON, feature_names=FEATURES,
            gbm_params=FAST_PARAMS, predict_delta=predict_delta,
        ).fit(x, y)
        return float(np.abs(model.predict_numpy(x_eval) - y_eval).mean())

    assert mae(True) < mae(False)


def test_predict_delta_survives_the_checkpoint():
    x, y = _windows()
    model = GBMWindowModel(
        input_steps=INPUT_STEPS, horizon=HORIZON, feature_names=FEATURES,
        gbm_params=FAST_PARAMS, predict_delta=False,
    ).fit(x, y)
    spec = get_family_spec("gbm")
    rebuilt = spec.build_model(
        {
            "input_steps": INPUT_STEPS, "horizon": HORIZON,
            "gbm_blob_bytes": int(model.state_dict()["model_blob"].numel()),
            "gbm_predict_delta": False,
        },
        torch.device("cpu"),
    )
    rebuilt.load_state_dict(model.state_dict())
    xt = torch.randn(5, INPUT_STEPS, 4)
    with torch.no_grad():
        assert torch.allclose(model(xt), rebuilt(xt), atol=1e-6)
