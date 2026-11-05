"""ConvTransformer: window contract, the three stem variants, causality, equivariance, registry.

The family exists for one paired comparison -- the multi-scale stem against a pointwise stem
with the same branch layout -- so the tests pin the properties that comparison rests on: the
stem never reads a later timestamp, a shifted input shifts the stem's features, and the
parameter difference between arm and control is exactly the extra temporal taps.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from common.model_spec import get_family_spec
from conv_transformer.model import ConvTransformerModel, TemporalStemBlock
from conv_transformer.spec import parse_kernel_sizes

T, F, H, D = 64, 4, 6, 16


def _model(**kw) -> ConvTransformerModel:
    args = dict(n_time_steps=T, n_features=F, d_model=D, n_heads=2, ff_units=32,
                n_blocks=1, prediction_horizon=H, dropout=0.0, kernel_sizes=(3, 7, 13))
    args.update(kw)
    return ConvTransformerModel(**args)


@pytest.mark.parametrize("stem", ["multiscale", "pointwise", "none"])
@pytest.mark.parametrize("encoder", ["transformer", "none"])
def test_forward_shape_every_variant(stem: str, encoder: str) -> None:
    model = _model(stem=stem, encoder=encoder)
    out = model(torch.randn(5, T, F))
    assert out.shape == (5, H)
    assert torch.isfinite(out).all()


def test_stem_is_causal_within_the_window() -> None:
    """Perturbing the future must leave every earlier stem feature untouched."""
    block = TemporalStemBlock(D, (3, 7, 13), dilation=2, dropout=0.0).eval()
    x = torch.randn(2, T, D)
    bumped = x.clone()
    bumped[:, 40:, :] += 3.0
    with torch.no_grad():
        a, b = block(x), block(bumped)
    assert torch.allclose(a[:, :40], b[:, :40], atol=1e-6)
    assert not torch.allclose(a[:, 40:], b[:, 40:])


def test_stem_is_shift_equivariant_away_from_the_left_boundary() -> None:
    """Moving the input pattern by s samples moves the feature response by s samples."""
    block = TemporalStemBlock(D, (3, 7, 13), dilation=1, dropout=0.0).eval()
    x = torch.randn(1, T, D)
    shift = 5
    shifted = torch.roll(x, shifts=shift, dims=1)
    with torch.no_grad():
        a, b = block(x), block(shifted)
    rf = 1 + (13 - 1)  # receptive field of the widest branch
    # Compare where both windows have a full, unpadded history.
    assert torch.allclose(a[:, rf : T - shift], b[:, rf + shift :], atol=1e-5)


def test_pointwise_control_reads_no_neighbour() -> None:
    block = TemporalStemBlock(D, (1, 1, 1), dilation=2, dropout=0.0).eval()
    x = torch.randn(2, T, D)
    bumped = x.clone()
    bumped[:, 10, :] += 5.0
    with torch.no_grad():
        a, b = block(x), block(bumped)
    changed = (a - b).abs().sum(dim=-1)[0] > 1e-6
    assert changed[10] and changed.sum() == 1


def test_parameter_delta_between_arm_and_control_is_the_extra_taps() -> None:
    arm = _model(stem="multiscale")
    control = _model(stem="pointwise")
    delta = arm.n_parameters() - control.n_parameters()
    assert delta == arm.stem_parameter_delta() == 2 * D * ((3 - 1) + (7 - 1) + (13 - 1))
    assert control.stem_parameter_delta() == 0


def test_receptive_field_arithmetic() -> None:
    model = _model(stem="multiscale", kernel_sizes=(3, 7, 13, 37))
    # block one: 1 + 36; block two at dilation 2: + 72
    assert model.stem_receptive_field() == 1 + 36 + 72
    assert _model(stem="none").stem_receptive_field() == 1


def test_the_last_token_has_lag_zero() -> None:
    """Position zero is the most recent sample, whatever the history length."""
    model = _model(stem="none")
    pe = model.pos.pe
    x = torch.zeros(1, T, D)
    with torch.no_grad():
        out = model.pos(x)
    assert torch.allclose(out[0, -1], pe[0])
    assert torch.allclose(out[0, 0], pe[T - 1])


def test_covariates_affect_output() -> None:
    model = _model().eval()
    x = torch.randn(3, T, F)
    bumped = x.clone()
    bumped[:, :, 1:] += 5.0
    with torch.no_grad():
        assert not torch.allclose(model(x), model(bumped))


def test_wrong_dims_rejected() -> None:
    with pytest.raises(ValueError, match="Expected"):
        _model()(torch.randn(5, T))


@pytest.mark.parametrize("bad", [{"stem": "conv"}, {"encoder": "lstm"}, {"kernel_sizes": (0, 3)}])
def test_bad_settings_rejected(bad: dict) -> None:
    with pytest.raises(ValueError):
        _model(**bad)


def test_family_spec_registered_and_rebuilds_from_meta() -> None:
    spec = get_family_spec("conv_transformer")
    assert spec.kind == "conv_transformer" and spec.n_features == 4
    meta = {"input_steps": T, "horizon": H, "d_model": D, "n_heads": 2, "ff_units": 32,
            "n_blocks": 1, "dropout": 0.0, "conv_stem": "pointwise",
            "conv_encoder": "transformer", "conv_kernels": [3, 7, 13, 37]}
    model = spec.build_model(meta, torch.device("cpu"))
    assert model.stem_kind == "pointwise" and model.kernel_sizes == (3, 7, 13, 37)
    assert model(torch.randn(2, T, F)).shape == (2, H)
    twin = spec.build_model(meta, torch.device("cpu"))
    twin.load_state_dict(model.state_dict())  # the checkpoint reloads into the same variant


def test_kernel_parsing() -> None:
    assert parse_kernel_sizes("") == (3, 7, 13, 37)
    assert parse_kernel_sizes("3, 7,13") == (3, 7, 13)
    assert parse_kernel_sizes([5, 9]) == (5, 9)
    with pytest.raises(ValueError):
        parse_kernel_sizes("0,3")


def test_default_size_is_what_the_design_document_says() -> None:
    """About 0.43 M parameters at width 96, three layers, kernels 3/7/13/37, 288 steps."""
    model = ConvTransformerModel(n_time_steps=288, stem="multiscale")
    assert 0.40e6 < model.n_parameters() < 0.46e6, model.n_parameters()
    assert model.stem_parameter_delta() == 2 * 96 * (2 + 6 + 12 + 36)


# ---- the long-context conditional pair, W27.4 and W27.5 ----------------------------------
#
# Two mechanisms are inert until an arm asks for them, and both tests below exist because
# "inert" is a claim about the past-only rows already on the board: their parameter counts,
# their forward signature and their arithmetic must be exactly what they were recorded with.


def test_a_past_only_model_is_unchanged_by_the_conditional_machinery() -> None:
    """No announced channels and no ragged floor: no new parameters, one forward argument."""
    plain = _model(stem="multiscale")
    assert plain.announced_channels == () and plain.min_input_steps == 0
    assert not hasattr(plain, "future_marker")
    conditional = _model(stem="multiscale", announced_channels=(3,))
    assert conditional.n_parameters() > plain.n_parameters()


def test_a_padded_short_history_forecasts_as_the_short_window_alone() -> None:
    """The invariant the ragged-history arms rest on.

    A live origin with only part of the context is handed the history it does have,
    left-padded with NaN. If padding changed the forecast, an arm would be scored on a
    window it was never fitted on, so the two must agree: the stem masks the padding, the
    encoder excludes it from attention, and the head's mean is taken over the readings.
    """
    model = _model(stem="multiscale", min_input_steps=16).eval()
    kept = 20
    short = torch.randn(3, kept, F)
    padded = torch.full((3, T, F), float("nan"))
    padded[:, T - kept :] = short
    with torch.no_grad():
        assert torch.allclose(model(padded), model(short), atol=1e-5)


def test_the_ragged_floor_truncates_only_while_training() -> None:
    """Eval is deterministic given the input; training draws a new history length per window."""
    model = _model(stem="multiscale", min_input_steps=16, dropout=0.0)
    x = torch.randn(8, T, F)
    model.eval()
    with torch.no_grad():
        assert torch.allclose(model(x), model(x))
    model.train()
    torch.manual_seed(0)
    with torch.no_grad():
        first, second = model(x), model(x)
    assert not torch.allclose(first, second)


def test_the_announced_block_reaches_the_forecast() -> None:
    model = _model(stem="multiscale", announced_channels=(2, 3)).eval()
    x = torch.randn(4, T, F)
    quiet = torch.full((4, H, F), float("nan"))
    meal = quiet.clone()
    meal[:, :, 3] = 40.0  # carbohydrates announced over the whole horizon
    with torch.no_grad():
        assert not torch.allclose(model(x, quiet), model(x, meal))


def test_an_unannounced_step_is_missing_rather_than_zero() -> None:
    """NaN and a genuine announced zero must not produce the same tokens."""
    model = _model(stem="multiscale", announced_channels=(3,)).eval()
    x = torch.randn(2, T, F)
    nothing = torch.full((2, H, F), float("nan"))
    zero = nothing.clone()
    zero[:, :, 3] = 0.0  # "no carbohydrates" is a statement; NaN is the absence of one
    with torch.no_grad():
        assert not torch.allclose(model(x, nothing), model(x, zero))


def test_the_two_halves_of_the_announced_contract_are_enforced() -> None:
    with pytest.raises(ValueError, match="channel 0"):
        _model(announced_channels=(0,))
    past_only = _model().eval()
    with pytest.raises(ValueError, match="past-only"):
        past_only(torch.randn(2, T, F), torch.full((2, H, F), float("nan")))
    conditional = _model(announced_channels=(3,)).eval()
    with pytest.raises(ValueError, match="without the announced block"):
        conditional(torch.randn(2, T, F))
    with pytest.raises(ValueError, match="announced block covers"):
        conditional(torch.randn(2, T, F), torch.full((2, H + 1, F), float("nan")))


def test_the_spec_rebuilds_a_conditional_ragged_model_from_metadata() -> None:
    """`submit` reads these back from the run's own `tuning_meta.json`, never from a flag."""
    spec = get_family_spec("conv_transformer")
    meta = {"input_steps": T, "horizon": H, "d_model": D, "n_heads": 2, "ff_units": 32,
            "n_blocks": 1, "dropout": 0.0, "conv_stem": "multiscale",
            "conv_encoder": "transformer", "conv_kernels": [3, 7, 13],
            "future_channels": "carbs,bolus", "min_input_steps": 16}
    model = spec.build_model(meta, torch.device("cpu"))
    # `feature_names` is (glucose, basal, bolus, carbs), so bolus is 2 and carbs is 3.
    assert model.announced_channels == (3, 2) and model.min_input_steps == 16
    twin = spec.build_model(meta, torch.device("cpu"))
    twin.load_state_dict(model.state_dict())
    assert spec.announced_names({"future_channels": "none"}) == ()
    with pytest.raises(ValueError, match="not channels of this family"):
        spec.announced_names({"future_channels": "insulin"})


def test_a_run_without_the_floor_never_builds_a_mask() -> None:
    """Deciding from the data would cost a device synchronisation on every forward."""
    assert _model(stem="multiscale").history_pad_mask(torch.randn(2, T, F)) is None
    ragged = _model(stem="multiscale", min_input_steps=16).eval()
    assert ragged.history_pad_mask(torch.randn(2, T, F)) is not None
