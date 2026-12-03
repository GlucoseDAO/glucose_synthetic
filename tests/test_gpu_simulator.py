"""The GPU simulator (``synthetic.gpu``), run on the CPU on a few people for one day."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

from synthetic.generators import uva_padova as up
from synthetic.gpu import check as LC
from synthetic.gpu import generator_behaviour as BT
from synthetic.gpu import life as BL

SEED = 20261201


def test_config_loads_every_setting():
    """Every behaviour setting comes from the YAML, and every generator setting is a field of the generator's Tuning."""
    life = BL.Life.load()
    assert {f.name for f in dataclasses.fields(BL.Life)} == set(BL.load_config()["behaviour"])
    assert set(life.checks_per_day) == {BL.LOOP, BL.PUMP, BL.MDI}
    assert isinstance(life.dose_bias, tuple)
    tuning = up.Tuning.from_json(None)
    for key in LC.SETTING:
        assert hasattr(tuning, key), key


def test_generator_never_doses_negative_insulin_with_a_high_target():
    """A loop target above 170 used to make the automatic bolus negative, which froze the person's insulin."""
    t = LC.tuning()
    t.loop_fraction, t.autobolus_fraction = 1.0, 1.0
    t.loop_target = [180.0, 190.0]
    plans = [BT.plan(i, SEED, t, 1) for i in range(4)]
    out = BT.Batch(plans, t, 1, "cpu", torch.float64).run()
    assert float(out["ins"].min()) >= 0.0
    assert torch.isfinite(out["gsub"]).all()


@pytest.mark.parametrize("days", [1])
def test_imperfect_people_run(days):
    """Imperfect people of every delivery mode run without negative insulin or non-finite glucose."""
    t = LC.tuning()
    life = BL.Life.load(mdi_share_of_open=0.5)
    plans = [BT.plan(i, SEED, t, days) for i in range(6)]
    extras = [BL.plan_life(p, t, life, days, SEED) for p in plans]
    plans, extras = BL.fit_settings(plans, extras, life, device="cpu")
    out = BL.LifeBatch(plans, extras, t, life, days, "cpu", torch.float64).run()
    assert float(out["ins"].min()) >= 0.0
    assert torch.isfinite(out["gsub"]).all()
    assert set(np.unique(out["mode"].cpu().numpy())) <= {BL.LOOP, BL.PUMP, BL.MDI}


def test_population_branches_replay_the_factual_run(tmp_path):
    """The unchanged future from a saved state reproduces the factual glucose; a larger bolus lowers glucose and a
    larger meal raises it."""
    import argparse

    from synthetic.gpu import population as POP

    args = argparse.Namespace(out=tmp_path, seed=SEED, days=2, moments=2, random_moments=4, workers=1,
                              rollout_batch=64, substeps=16, compile=False)
    report = POP.generate([0, 1, 2], args, device="cpu", dtype=torch.float64)
    assert report["people"] == 3
    for i in range(3):
        z = np.load(tmp_path / f"person_{i:05d}.npz")
        assert float(z["replay_diff"]) < 1e-6
        assert z["trace"].shape[1] == POP.FUTURE_MIN // POP.STEP + 1
        eff = (z["trace_true"] - z["base_trace_true"])[:, -1]
        for k, s, e in zip(z["kind"], z["scale"], eff):
            if k == "bolus_scale" and s > 1:
                assert e <= 1e-6
            if k == "meal_scale" and s > 1:
                assert e >= -1e-6
