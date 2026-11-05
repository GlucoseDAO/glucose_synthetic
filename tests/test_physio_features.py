"""The benefit check's features are past-only and line up with their names."""
from __future__ import annotations

import numpy as np

from synthetic.physio_features import (
    HISTORY, HORIZONS, MODEL_NAMES, PROJECTION_NAMES, RAW_NAMES, feature_sets, origin_table,
)
from synthetic.realism import compare, person_metrics


def _series(n=900, seed=0):
    rng = np.random.default_rng(seed)
    g = 140 + 30 * np.sin(np.arange(n) / 40.0) + rng.normal(0, 3, n)
    basal = rng.uniform(0.5, 1.5, n)
    bolus = (rng.random(n) < 0.03) * rng.uniform(1, 6, n)
    carbs = (rng.random(n) < 0.02) * rng.uniform(15, 70, n)
    return g, np.ones(n, bool), basal, bolus, carbs


def test_shapes_and_names_agree():
    g, obs, basal, bolus, carbs = _series()
    t = origin_table(g, obs, basal, bolus, carbs, stride=12)
    sets = feature_sets(t)
    assert sets["raw"].shape[1] == len(RAW_NAMES)
    assert sets["model"].shape[1] == len(RAW_NAMES) + len(MODEL_NAMES)
    assert sets["projection"].shape[1] == len(RAW_NAMES) + len(MODEL_NAMES) + len(PROJECTION_NAMES)
    assert t["y"].shape == (len(t["origins"]), len(HORIZONS))
    assert t["origins"].min() >= HISTORY - 1 and t["origins"].max() + max(HORIZONS) < len(g)
    assert np.isfinite(sets["projection"]).all()


def test_targets_are_the_glucose_that_follows_each_origin():
    g, obs, basal, bolus, carbs = _series()
    t = origin_table(g, obs, basal, bolus, carbs, stride=24)
    for j, h in enumerate(HORIZONS):
        np.testing.assert_allclose(t["y"][:, j], g[t["origins"] + h], rtol=1e-6)


def test_features_at_an_origin_ignore_everything_after_it():
    g, obs, basal, bolus, carbs = _series()
    base = origin_table(g, obs, basal, bolus, carbs, stride=12)
    cut = int(base["origins"][len(base["origins"]) // 2])
    g2, b2, u2, c2 = g.copy(), basal.copy(), bolus.copy(), carbs.copy()
    g2[cut + 1:] += 80.0
    b2[cut + 1:] = 3.0
    u2[cut + 1:] = 9.0
    c2[cut + 1:] = 99.0
    moved = origin_table(g2, obs, b2, u2, c2, stride=12)
    keep_a = base["origins"] <= cut
    keep_b = moved["origins"] <= cut
    assert keep_a.sum() == keep_b.sum() > 0
    for key in ("raw", "model", "projection"):
        np.testing.assert_allclose(base[key][keep_a], moved[key][keep_b], atol=1e-4, err_msg=key)


def test_an_origin_needs_a_real_reading_at_every_target():
    g, obs, basal, bolus, carbs = _series()
    obs = obs.copy()
    obs[500] = False
    t = origin_table(g, obs, basal, bolus, carbs, stride=1)
    reads = {int(o) for o in t["origins"]}
    assert 500 not in reads and all(500 - o not in HORIZONS for o in reads) and 500 - 0 not in reads


def test_a_series_shorter_than_a_day_gives_nothing():
    g, obs, basal, bolus, carbs = _series(n=300)
    assert origin_table(g, obs, basal, bolus, carbs, stride=12) is None


def test_realism_gate_flags_a_cohort_outside_the_real_band():
    rng = np.random.default_rng(1)

    def cohort(mean, n=30):
        out = []
        for _ in range(n):
            g = np.clip(rng.normal(mean, 40, 288 * 4), 40, 400)
            carbs = (rng.random(288 * 4) < 0.01) * 50.0
            out.append(person_metrics(g, np.full(288 * 4, 1.0), np.zeros(288 * 4), carbs))
        return out

    rows, passed = compare(cohort(150), cohort(150))
    assert passed
    rows, passed = compare(cohort(150), cohort(260))
    assert not passed and any(r["metric"] == "mean_glucose" and not r["inside"] for r in rows)
