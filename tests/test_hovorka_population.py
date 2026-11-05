"""Selection must preserve clinical coverage and reject numerical failures."""
import numpy as np
import polars as pl

from synthetic.hovorka_hybrid.calibrated import TreatmentProfile
from synthetic.hovorka_hybrid.model import ClinicalProfile, MMOL_PER_GRAM, STEPS
from synthetic.hovorka_hybrid.population import (
    balanced_selection, choose_robust, numerical_mask, proposed_pairs, record_inputs,
)
from synthetic.hovorka_hybrid.window_audit import complete_day_blocks


def test_joint_pair_proposals_are_unique_and_preserve_previous_template_order():
    pairs = proposed_pairs(20261028)
    assert len(pairs) == len(set(pairs)) == 96
    assert len({b for _, b in pairs}) == 20
    assert all(sum(j==p for j, _ in pairs)==6 for p in range(16))
    old = np.resize(np.random.default_rng(20261028).permutation(20), 32)
    assert pairs[:32] == [(i % 16, int(old[i])) for i in range(32)]


def test_best_average_cannot_override_a_bad_calendar():
    # Candidate 0 fits better but failed numerical criteria on calendar 2.
    loss = np.array([[.1, 1.], [.1, 1.1]])
    valid = np.array([[True, True], [False, True]])
    chosen, info = choose_robust(loss, valid, [(1., 1., 1.), (.5, 1., 1.)])
    assert chosen == 1 and info["feasible_candidates"] == 1
    assert choose_robust(loss, np.zeros_like(valid), [(1.,)*3, (.5, 1., 1.)])[0] is None


def test_rejection_does_not_silently_reweight_clinical_groups():
    selections = [{"profile_index": j, "pair_index": i, "grid": 0, "objective": float(i)}
                  for i, j in enumerate((0, 0, 0, 1, 1))]
    chosen, info = balanced_selection(selections, 2)
    assert info["quota_per_profile"] == 2
    assert [c["pair_index"] for c in chosen] == [0, 1, 3, 4]
    assert balanced_selection(selections, 3)[0] == []


def test_input_streams_survive_reordering_pool_growth_and_longer_simulation():
    profiles = [ClinicalProfile(str(i), .5, 100., 120., .8, 120.) for i in range(2)]
    policies = [TreatmentProfile(str(i), 10., 8., .7, 12., 12, 1.5) for i in range(2)]
    pairs = [(0, 1), (1, 2), (0, 3)]
    fit = {"day_log_carb_phi": .4, "day_log_carb_sd": .6}
    a = record_inputs(profiles, policies, pairs, 3, 42, fit)
    b = record_inputs(profiles, policies, pairs[1:][::-1], 4, 42, fit)
    for first, second in zip(a, b):
        np.testing.assert_array_equal(first[2], second[0, :3*STEPS])
        np.testing.assert_array_equal(first[1], second[1, :3*STEPS])
    np.testing.assert_allclose(a[0].sum(axis=1)*5/MMOL_PER_GRAM, a[3].sum(axis=1))


def test_nan_or_any_negative_hidden_state_invalidates_numerical_qualification():
    result = numerical_mask([0., .002, 0., np.nan], [0., 0., .000001, 0.], [0., 0., 0., 0.])
    np.testing.assert_array_equal(result, [True, False, False, False])


def test_embedding_windows_never_fill_missing_glucose_or_bridge_timestamp_gaps():
    dates = np.datetime64("2020-01-01", "us") + np.arange(3*STEPS)*np.timedelta64(5, "m")
    dates[STEPS+144:2*STEPS] += np.timedelta64(60, "s")
    glucose = 100 + np.arange(3*STEPS)*.01
    glucose[10] = np.nan
    f = pl.DataFrame({"id": ["real"]*len(dates), "date": dates, "CGM": glucose})
    blocks = complete_day_blocks(f)
    assert len(blocks)==1
    np.testing.assert_array_equal(blocks[0]["CGM"].to_numpy(), glucose[2*STEPS:])
