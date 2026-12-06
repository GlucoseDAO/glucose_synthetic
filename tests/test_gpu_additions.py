"""Insulin types and the rescue gut (``docs/synthetic/ADDITIONS.md``): unit checks against the evidence file's table,
and the original model kept when both are off. Run on the CPU."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

from synthetic.generators import uva_padova as up
from synthetic.gpu import additions as AD
from synthetic.gpu import check as LC
from synthetic.gpu import generator_behaviour as BT
from synthetic.gpu import insulin as IN
from synthetic.gpu import life as BL
from synthetic.gpu import patient as U

SEED = 20261201
F64 = torch.float64


def _body(name="adult#010"):
    patients, _, _ = up._tables()
    row = patients.loc[name]
    _, T1DPatient, _ = up._simglucose()
    return row, np.array([float(row[n]) for n in U.PARAMS]), np.array(T1DPatient(row.copy(), seed=1).state, float)


def _absorption(params, tau, minutes=720):
    """Insulin appearance in plasma (ka1 x10 + ka2 x11) after 1 U at minute 0, per minute, with no basal; one lane
    per row of ``params`` (B, P) and ``tau`` (B,)."""
    params, tau = np.atleast_2d(params), np.atleast_1d(tau)
    B = len(params)
    pts = U.Patients(torch.tensor(params, dtype=F64), torch.zeros(B, 13, dtype=F64), 4,
                     tau=torch.tensor(tau, dtype=F64))
    ra = []
    for m in range(minutes):
        pts.step(torch.zeros(B, dtype=F64), torch.full((B,), 1.0 if m == 0 else 0.0, dtype=F64))
        ra.append((pts.p["ka1"] * pts.x[:, 10] + pts.p["ka2"] * pts.x[:, 11]).numpy())
    return np.stack(ra, 1)


def _plasma(ra, ke=0.113):
    """The plasma curve of the evidence fit: appearance into one compartment cleared at ``ke`` per minute; onset (2 %
    of peak), half of peak and peak, minutes."""
    c, out = 0.0, [0.0]
    for r in ra:
        c += r - ke * c
        out.append(c)
    out = np.array(out)
    i = int(out.argmax())
    return float(np.argmax(out >= 0.02 * out[i])), float(np.argmax(out >= out[i] / 2)), float(i)


# Onset, half of peak and peak of plasma insulin, minutes: INSULIN_AND_RESCUE_EVIDENCE.md, "What the simulator takes".
TABLE = {"standard": (7.0, 24.5, 64.0), "fiasp": (4.2, 17.0, 53.0), "lyumjev": (1.3, 12.3, 37.0),
         "regular": (12.0, 34.0, 87.0)}


@pytest.mark.parametrize("pump", [False, True])
def test_insulin_types_reproduce_their_rows(pump):
    """A body with the standard row's kd and ka2 gets each type's row back, by injection and by pump; by injection,
    the plasma curve's onset, half of peak and peak match the evidence table to within 3 minutes."""
    _, params, _ = _body()
    kd, ka1, ka2 = (U.PARAMS.index(n) for n in ("kd", "ka1", "ka2"))
    params[kd], params[ka2] = IN.INJECTION[IN.STANDARD][0], IN.INJECTION[IN.STANDARD][2]
    rows = [IN.apply_type(params, kind, pump) for kind in IN.TYPES]
    table = IN.PUMP if pump else IN.INJECTION
    for kind, (body, tau) in zip(IN.TYPES, rows):
        assert np.allclose([body[kd], body[ka1], body[ka2], tau], table[kind])
    ra = _absorption(np.stack([b for b, _ in rows]), np.array([t for _, t in rows]))
    for kind, r in zip(IN.TYPES, ra):
        got = _plasma(r)
        print(kind, "pump" if pump else "injection", got)
        if not pump:
            assert np.allclose(got, TABLE[kind], atol=3.0), (kind, got)


def test_insulin_delay_conserves_every_unit_and_shifts_the_curve():
    _, params, _ = _body()
    a0, a = _absorption(np.stack([params, params]), np.array([0.0, 4.5]))
    assert abs(a0.sum() - a.sum()) < 1e-3
    assert np.allclose(a[5:], 0.5 * (a0[1:-4] + a0[:-5]), atol=1e-6)


def test_delay_and_rescue_gut_off_keep_the_original_model():
    """tau of zero and the rescue gut with nothing in it give the original model's glucose to rounding."""
    _, params, x0 = _body()
    p, x = torch.tensor(params[None], dtype=F64), torch.tensor(x0[None], dtype=F64)
    runs = [U.Patients(p, x, 16), U.Patients(p, x, 16, tau=torch.zeros(1, dtype=F64)),
            U.Patients(p, x, 16, rescue_gut=True)]
    for m in range(600):
        cho = torch.tensor([40.0 if m == 60 else 0.0], dtype=F64)
        ins = torch.tensor([0.02 + (3.0 if m == 60 else 0.0)], dtype=F64)
        for r in runs:
            r.step(cho, ins)
    g = [float(r.gsub()[0]) for r in runs]
    assert abs(g[0] - g[1]) < 1e-9 and abs(g[0] - g[2]) < 1e-9


def _half_absorbed(params, rescue, grams=15.0, minutes=600):
    """Minutes until half of a dose of carbohydrate has appeared in plasma, through the rescue or the meal gut."""
    pts = U.Patients(torch.tensor(params[None], dtype=F64), torch.zeros(1, 13, dtype=F64), 4, rescue_gut=True)
    ra = []
    for m in range(minutes):
        dose = torch.tensor([grams if m == 0 else 0.0], dtype=F64)
        zero = torch.zeros(1, dtype=F64)
        pts.step(zero if rescue else dose, zero, dose if rescue else zero)
        x = pts.x[0]
        ra.append(float(U.RESCUE_GUT["kabs"] * x[15] if rescue else pts.p["kabs"][0] * x[2]))
    cum = np.cumsum(ra)
    return float(np.argmax(cum >= cum[-1] / 2)) + 1.0


def test_rescue_is_half_absorbed_at_about_42_minutes_and_a_meal_at_about_71():
    _, params, _ = _body()
    assert abs(_half_absorbed(params, rescue=True) - 42.0) <= 3.0
    mixed = params.copy()       # the mixed-meal gut of the same paper (Dalla Man, Camilleri, Cobelli 2006)
    for k, v in {"kmax": 0.054, "kmin": 0.006, "kabs": 0.071, "b": 0.69, "d": 0.17}.items():
        mixed[U.PARAMS.index(k)] = v
    assert abs(_half_absorbed(mixed, rescue=False) - 71.0) <= 4.0


def test_types_are_drawn_from_the_mode_shares():
    rng = np.random.default_rng(0)
    kinds = [IN.draw_type(rng, 0.15, 0.0, 0.05) for _ in range(20000)]
    assert abs(kinds.count(IN.FIASP) / 20000 - 0.15) < 0.01
    assert abs(kinds.count(IN.REGULAR) / 20000 - 0.05) < 0.01
    assert IN.LYUMJEV not in kinds


def test_people_with_both_additions_run_and_keep_their_draws():
    """With both additions the same people (meals, modes) run without negative insulin or non-finite glucose, every
    person carries a type, and rescue carbs are counted as eaten."""
    t = LC.tuning()
    off = BL.Life.load(mdi_share_of_open=0.5)
    on = dataclasses.replace(off, insulin_types=True, rescue_gut=True, regular_share={0: 0.3, 1: 0.3, 2: 0.3})
    plans = [BT.plan(i, SEED, t, 1) for i in range(6)]
    a = [BL.plan_life(p, t, off, 1, SEED) for p in plans]
    b = [BL.plan_life(p, t, on, 1, SEED) for p in plans]
    assert all(np.array_equal(x.meals, y.meals) and x.mode == y.mode for x, y in zip(a, b))
    assert all(x.insulin_type == "template" for x in a) and all(y.insulin_type in IN.TYPES for y in b)
    plans, b = BL.fit_settings(plans, b, on, device="cpu")
    out = BL.LifeBatch(plans, b, t, on, 1, "cpu", F64).run()
    assert float(out["ins"].min()) >= 0.0 and torch.isfinite(out["gsub"]).all()
    assert bool((out["carb"] >= out["rescue"] - 1e-9).all())


def test_population_replays_with_both_additions(tmp_path, monkeypatch):
    import argparse

    from synthetic.gpu import population as POP
    load = BL.Life.load
    monkeypatch.setattr(BL.Life, "load", classmethod(lambda cls, *a, **k: dataclasses.replace(
        load(*a, **k), insulin_types=True, rescue_gut=True, fiasp_share={0: 0.5, 1: 0.5, 2: 0.0})))
    args = argparse.Namespace(out=tmp_path, seed=SEED, days=2, moments=2, random_moments=4, workers=1,
                              rollout_batch=64, substeps=16, compile=False)
    POP.generate([0, 1, 2], args, device="cpu", dtype=F64)
    for i in range(3):
        z = np.load(tmp_path / f"person_{i:05d}.npz")
        assert float(z["replay_diff"]) < 1e-6
        assert str(z["insulin_type"]) in IN.TYPES


def test_aimed_statistics_on_a_made_up_record():
    g = np.full(300, 120.0)
    g[100:] = np.r_[np.linspace(200, 100, 24), np.full(176, 100.0)]
    bolus, carbs = np.zeros(300), np.zeros(300)
    bolus[100], carbs[5] = 2.0, 30.0
    (half, nadir, per_unit, rise), = AD.correction_response(g, bolus, carbs)
    assert half == 60.0 and nadir == 115.0 and per_unit == 50.0
    basal = np.full(300, 1.0)
    assert len(AD.correction_response(g, bolus, carbs, basal)) == 1
    basal[110] = 0.0                       # the basal changed during the window: not a fair correction
    assert AD.correction_response(g, bolus, carbs, basal) == []
    g = np.full(100, 100.0)
    g[50:56] = 60.0
    g[56:] = 90.0
    (t70, t80, g30, g60, top), = AD.low_recovery(g)
    assert (t70, t80, g30, g60, top) == (30.0, 30.0, 90.0, 90.0, 90.0)


def test_action_scaling_keeps_the_basal_steady_state_and_strengthens_a_unit():
    """Scaled insulin action leaves glucose at basal where it was, and makes one unit lower glucose more and sooner."""
    row, params, x0 = _body()
    basal = float(row.u2ss * row.BW / 6000.0)
    scaled = IN.apply_action(params, 2.0, 1.5)
    p = torch.tensor(np.stack([params, scaled, params, scaled]), dtype=F64)
    pts = U.Patients(p, torch.tensor(np.stack([x0] * 4), dtype=F64), 4)
    g = []
    for m in range(240):
        ins = torch.full((4,), basal, dtype=F64)
        if m == 0:
            ins[2:] += 1.0
        pts.step(torch.zeros(4, dtype=F64), ins)
        g.append(pts.gsub().numpy().copy())
    g = np.array(g)
    assert abs(g[-1, 0] - g[0, 0]) < 0.5 and abs(g[-1, 1] - g[0, 1]) < 0.5
    drop_template, drop_scaled = g[:, 0] - g[:, 2], g[:, 1] - g[:, 3]
    assert drop_scaled[-1] > 1.5 * drop_template[-1]
    assert drop_scaled[60] / drop_scaled[-1] > drop_template[60] / drop_template[-1]


def test_people_with_scaled_action_run_with_titrated_meal_doses():
    t = LC.tuning()
    off = BL.Life.load(mdi_share_of_open=0.5)
    on = dataclasses.replace(off, insulin_action=True, action_sensitivity=(2.0, 0.2), action_speed=(1.5, 0.0))
    plans = [BT.plan(i, SEED, t, 1) for i in range(4)]
    a = [BL.plan_life(p, t, off, 1, SEED) for p in plans]
    b = [BL.plan_life(p, t, on, 1, SEED) for p in plans]
    _, a = BL.fit_settings(plans, a, off, device="cpu")
    plans, b = BL.fit_settings(plans, b, on, device="cpu")
    assert all(x.action != (1.0, 1.0) and x.base_params is not None for x in b)
    assert sum(x.boluses.sum() for x in b) < sum(x.boluses.sum() for x in a)
    assert sum(x.cf_true for x in b) > sum(x.cf_true for x in a)
    batch = BL.LifeBatch(plans, b, t, on, 1, "cpu", F64)
    vmx = U.PARAMS.index("Vmx")
    assert np.allclose(batch.pts.p["Vmx"].numpy(), [x.params[vmx] for x in b])   # the scaled bodies are simulated
    out = batch.run()
    assert torch.isfinite(out["gsub"]).all() and float(out["ins"].min()) >= 0.0


def test_meal_composition_leaves_the_reference_meal_and_follows_its_rules():
    """The Mayo meal keeps the template gut; fat slows it; fat lowers sensitivity from 2 h; protein adds late
    glucose only past its thresholds; diets scale carbohydrate and keep energy."""
    from synthetic.gpu import meals as ME
    life = dataclasses.replace(BL.Life.load(), meal_composition=True, meal_fat_resistance=True,
                               meal_protein_glucose=True, meal_fat_protein_log_sd=0.0)
    bw = 70.0
    T = 1440
    meals = np.zeros(T)
    meals[480] = 0.45 * 10 * bw / 4      # a Mayo-sized standard breakfast: 10 kcal/kg, 45 % carbohydrate
    gut, si, ra, table = ME.plan_meals(meals, bw, life, np.random.default_rng(0), "standard")
    fat, prot = table[0, 2], table[0, 3]
    assert np.isclose(gut[480], max(np.exp(-life.meal_kf * (fat - ME.F_REF * bw) - life.meal_kp * (prot - ME.P_REF * bw)),
                                    life.meal_gut_floor))
    assert si[480 + 100] == 1.0 and np.isclose(si[480 + 200], 1 - 0.0035 * fat) and si[480 + 700] == 1.0
    assert ra[:480 + 90].sum() == 0 and np.isclose(ra.sum(), 0.2 * prot, rtol=1e-6)
    assert np.argmax(ra) - 480 == 270
    small = np.zeros(T)
    small[480] = 5.0                        # 5 g of carbohydrate brings under 12.5 g of protein
    assert ME.plan_meals(small, bw, life, np.random.default_rng(0), "standard")[2].sum() == 0
    for c, f, p, k in ME.DIETS.values():
        assert np.isclose(c + f + p, 1.0) and 0 < k <= 1.0
    assert ME.DIETS["low"][3] < ME.DIETS["standard"][3] and ME.DIETS["low"][1] > ME.DIETS["standard"][1]


def test_wizard_logging_enters_bolused_meals_at_their_bolus_and_off_keeps_the_logs():
    """Off, the logs are the generator's. On with every bolused meal entered by the calculator and nothing late, each
    logged gram sits on a minute where a bolus was given or on a meal's own minute, the eaten carbs, boluses and modes
    do not move, and the logs land on the bolus minutes far more often than off."""
    t = LC.tuning()
    off = BL.Life.load(mdi_share_of_open=0.5)
    on = dataclasses.replace(off, wizard_logging=True, wizard_share={0: 1.0, 1: 1.0, 2: 1.0},
                             late_log_share={0: 0.0, 1: 0.0, 2: 0.0})
    plans = [BT.plan(i, SEED, t, 3) for i in range(8)]
    a = [BL.plan_life(p, t, off, 3, SEED) for p in plans]
    b = [BL.plan_life(p, t, on, 3, SEED) for p in plans]
    assert all(np.array_equal(x.meals, y.meals) and np.array_equal(x.boluses, y.boluses) and x.mode == y.mode
               for x, y in zip(a, b))
    at_bolus = lambda x: float(x.logged[x.boluses > 0].sum() / max(x.logged.sum(), 1e-9))  # noqa: E731
    assert np.mean([at_bolus(y) for y in b]) > np.mean([at_bolus(x) for x in a]) + 0.3
    for y in b:
        ok = (y.boluses > 0) | (y.meals > 0)
        assert float(y.logged[~ok].sum()) == 0.0


def test_logging_summary_reads_a_made_up_record():
    bolus = np.zeros(100); carbs = np.zeros(100)
    bolus[[10, 40, 70]] = 2.0
    carbs[[10, 44, 90]] = 30.0             # at the bolus, 20 minutes after one, and alone
    s = AD.logging_summary([(None, bolus, carbs, None, "pump")])
    assert s["carb_entries"] == 3 and s["at_bolus_step"] == pytest.approx(1 / 3, abs=1e-3)
    assert s["no_bolus_within_1h"] == pytest.approx(1 / 3, abs=1e-3) and s["entered_15min_or_more_after"] == pytest.approx(1 / 3, abs=1e-3)
    assert s["boluses_with_carbs_within_1h"] == pytest.approx(2 / 3, abs=1e-3)
