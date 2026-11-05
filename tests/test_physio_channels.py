"""The model channels follow Tidepool's curves and never read a step after the one they describe."""
from __future__ import annotations

import numpy as np
import pytest

from synthetic.physio_channels import (
    KERNEL_STEPS,
    PhysioParams,
    carb_kernels,
    insulin_kernels,
    physio_channels,
    projection_channels,
)


def _palerm_reference(amount: float, isf: float, tau1: float, tau2: float, minutes: int):
    """``PalermInsulinModel.run`` written out again, one unit of formula per line."""
    t = np.arange(minutes)
    insulin = amount * (1.0 / (tau2 - tau1)) * (np.exp(-t / tau2) - np.exp(-t / tau1))
    cleared = np.cumsum(insulin)
    return (amount - cleared)[::5], (-1.0 * isf * cleared)[::5]


def _cescon_reference(grams: float, isf: float, cir: float, tau: float, theta: float, steps: int):
    t = np.arange(0, steps * 5, 5)
    return (isf / cir) * grams * (1 - np.exp((theta - t) / tau)) * np.heaviside(t - theta, 1)


def test_insulin_kernel_matches_the_palerm_formula():
    p = PhysioParams()
    iob, effect = insulin_kernels(p)
    ref_iob, ref_effect = _palerm_reference(1.0, p.isf, p.tau1, p.tau2, KERNEL_STEPS * 5)
    np.testing.assert_allclose(iob, ref_iob, atol=1e-12)
    np.testing.assert_allclose(effect, ref_effect, atol=1e-9)
    assert iob[0] == pytest.approx(1.0)
    assert effect[-1] < -0.97 * p.isf


def test_carb_kernel_matches_the_cescon_formula():
    p = PhysioParams()
    cob, effect = carb_kernels(p)
    np.testing.assert_allclose(effect, _cescon_reference(1.0, p.isf, p.cir, 34, p.carb_theta, KERNEL_STEPS), atol=1e-12)
    assert cob[0] == 1.0 and cob[4] == 1.0  # nothing is absorbed during the 20-minute delay
    assert effect[-1] == pytest.approx(p.isf / p.cir, rel=0.01)


def test_the_tidepool_package_agrees_when_it_is_installed():
    models = pytest.importorskip("tidepool_data_science_models.models.treatment_models")
    p = PhysioParams()
    _, bg_delta, _, iob = models.PalermInsulinModel(isf=p.isf, cir=p.cir, tau1=p.tau1, tau2=p.tau2).run(
        8, insulin_amount=1.0, five_min=True)
    ours_iob, ours_effect = insulin_kernels(p)
    np.testing.assert_allclose(ours_iob, iob, atol=1e-9)
    np.testing.assert_allclose(np.diff(ours_effect, prepend=0.0), bg_delta, atol=1e-9)


def test_one_bolus_and_one_meal_trace_the_kernels():
    n = 120
    basal, bolus, carbs = np.zeros(n), np.zeros(n), np.zeros(n)
    bolus[10], carbs[10] = 4.0, 60.0
    out = physio_channels(basal, bolus, carbs)
    iob_k, ins_cum = insulin_kernels(PhysioParams())
    np.testing.assert_allclose(out["iob"][10:10 + 20], 4.0 * iob_k[:20], rtol=1e-5)
    assert np.all(out["iob"][:10] == 0) and np.all(out["cob"][:10] == 0)
    # Over the whole kernel the model moves glucose by -ISF per unit and +ISF/CIR per gram.
    assert out["insulin_rate"][10:10 + KERNEL_STEPS].sum() == pytest.approx(4.0 * ins_cum[-1], rel=1e-4)
    assert out["carb_rate"][10:10 + KERNEL_STEPS].sum() == pytest.approx(60.0 * 50.0 / 12.0, rel=0.01)


def test_a_steady_basal_is_not_a_push_on_glucose():
    n = 288 * 3
    out = physio_channels(np.full(n, 1.2), np.zeros(n), np.zeros(n))
    assert np.abs(out["insulin_rate"]).max() < 1e-4
    assert out["iob"][-1] > 0.0


def test_a_basal_suspension_raises_glucose():
    n = 288 * 3
    basal = np.full(n, 1.2)
    basal[600:640] = 0.0
    out = physio_channels(basal, np.zeros(n), np.zeros(n))
    assert out["insulin_rate"][600:650].max() > 0.0


def test_channels_never_read_a_later_step():
    rng = np.random.default_rng(0)
    n = 600
    basal = rng.uniform(0.2, 2.0, n)
    bolus = (rng.random(n) < 0.04) * rng.uniform(1, 8, n)
    carbs = (rng.random(n) < 0.03) * rng.uniform(10, 80, n)
    cut = 300
    base = {**physio_channels(basal, bolus, carbs), **projection_channels(basal, bolus, carbs)}
    b2, u2, c2 = basal.copy(), bolus.copy(), carbs.copy()
    b2[cut + 1:] = rng.uniform(0, 3, n - cut - 1)
    u2[cut + 1:] = rng.uniform(0, 9, n - cut - 1)
    c2[cut + 1:] = rng.uniform(0, 90, n - cut - 1)
    changed = {**physio_channels(b2, u2, c2), **projection_channels(b2, u2, c2)}
    for name in base:
        np.testing.assert_allclose(base[name][: cut + 1], changed[name][: cut + 1], atol=1e-5, err_msg=name)
    # ... and a change at or before the cut does move the channel, so the test can fail.
    u3 = bolus.copy()
    u3[cut] += 5.0
    assert not np.allclose(physio_channels(basal, u3, carbs)["iob"][cut], base["iob"][cut])


def test_missing_values_count_as_nothing_logged():
    n = 50
    nan = np.full(n, np.nan)
    out = physio_channels(nan, nan, nan)
    for name, values in out.items():
        assert np.isfinite(values).all() and not values.any(), name


def test_projection_is_the_model_effect_still_to_come():
    n = 200
    bolus = np.zeros(n)
    bolus[5] = 2.0
    zeros = np.zeros(n)
    proj = projection_channels(zeros, bolus, zeros, horizons=(6, 24))
    _, cum = insulin_kernels(PhysioParams(), KERNEL_STEPS + 24)
    # Right after the dose, 30 minutes ahead the model expects cum[6] - cum[0]; 120 minutes, cum[24] - cum[0].
    assert proj["proj_insulin_h6"][5] == pytest.approx(2.0 * (cum[6] - cum[0]), rel=1e-5)
    assert proj["proj_insulin_h24"][5] == pytest.approx(2.0 * (cum[24] - cum[0]), rel=1e-5)
    assert proj["proj_insulin_h24"][5] < proj["proj_insulin_h6"][5] < 0
