"""NeuralForecast family: window contract, registry wiring, checkpoint round-trip."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("neuralforecast")

from common.model_spec import get_family_spec
from nf_baselines.nf_model import NFWindowModel, nf_arch_names, resolve_nf_class

FEATURES = ("glucose", "basal", "bolus", "carbs")


def _model(arch: str = "NHITS", *, input_steps: int = 32, horizon: int = 6):
    return NFWindowModel(
        arch=arch,
        input_steps=input_steps,
        horizon=horizon,
        feature_names=FEATURES,
        nf_kwargs={"mlp_units": 3 * [[8, 8]]} if arch == "NHITS" else {},
    )


def test_forward_maps_windows_to_horizon():
    model = _model()
    out = model(torch.randn(5, 32, 4))
    assert out.shape == (5, 6)
    assert torch.isfinite(out).all()


def test_covariates_reach_the_forecast():
    model = _model().eval()
    x = torch.randn(3, 32, 4)
    bumped = x.clone()
    bumped[:, :, 1:] += 5.0
    with torch.no_grad():
        assert not torch.allclose(model(x), model(bumped))


def test_univariate_arch_drops_covariates():
    model = _model("PatchTST")
    assert model.hist_exog == ()
    assert model.drops_covariates
    assert model(torch.randn(2, 32, 4)).shape == (2, 6)


def test_wrong_history_length_is_rejected():
    with pytest.raises(ValueError, match="history steps"):
        _model()(torch.randn(2, 16, 4))


def test_multivariate_and_recurrent_archs_are_refused():
    with pytest.raises(ValueError, match="recurrent"):
        resolve_nf_class("LSTM")
    with pytest.raises(ValueError, match="Unknown NeuralForecast"):
        resolve_nf_class("NotAModel")
    assert "NHITS" in nf_arch_names()
    assert "LSTM" not in nf_arch_names()


def test_spec_builds_from_meta_and_state_round_trips(tmp_path):
    spec = get_family_spec("nf")
    assert spec.kind == "nf"
    meta = {
        "nf_arch": "NHITS",
        "input_steps": 32,
        "horizon": 6,
        "seed": 7,
        "nf_kwargs": {"mlp_units": 3 * [[8, 8]]},
    }
    model = spec.build_model(meta, torch.device("cpu")).eval()
    ckpt = tmp_path / "best_model.pt"
    torch.save(model.state_dict(), ckpt)

    restored = spec.build_model(meta, torch.device("cpu"))
    restored.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    restored.eval()
    x = torch.randn(4, 32, 4)
    with torch.no_grad():
        assert torch.allclose(model(x), restored(x))
