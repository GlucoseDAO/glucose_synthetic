"""Protocol checks use an explicit toy predictor; they are not model study results."""
from __future__ import annotations

import numpy as np
import pytest

from synthetic.past_only_probe import bootstrap_difference, evaluate, validate_windows


def windows():
    history = np.zeros((4, 288, 4), dtype=np.float32)
    history[:, :, 0] = 150
    truth = np.full((4, 24), 150, dtype=np.float32)
    return history, truth, np.array(["a", "a", "b", "c"])


def test_protocol_only_passes_histories_and_keeps_event_units_and_base_inputs():
    history, truth, subjects = windows()
    original = history.copy()

    def toy_predict(x):
        assert x.shape[1:] == (288, 4)
        response = (x[:, :, 3].sum(axis=1) - 10 * x[:, :, 2].sum(axis=1))[:, None]
        return np.full((len(x), 24), 150) + response

    summary, arrays = evaluate(toy_predict, history, truth, subjects)
    np.testing.assert_array_equal(history, original)
    assert summary["mard"] == 0
    assert summary["mae_mgdl"] == 0
    assert summary["routes"]["carbs_at_origin"]["mean_change_120min_mgdl"] == 60
    assert summary["routes"]["bolus_at_origin"]["mean_change_120min_mgdl"] == -60
    assert all(r["sign"] and r["dose"] for r in summary["routes"].values())
    assert summary["meal_bolus_offset"] is True
    np.testing.assert_array_equal(arrays["subjects"], subjects)


def test_future_rows_and_misaligned_truth_are_rejected():
    history, truth, subjects = windows()
    with pytest.raises(ValueError, match="no future rows"):
        validate_windows(np.pad(history, ((0, 0), (0, 1), (0, 0))), truth, subjects)
    with pytest.raises(ValueError, match="align"):
        validate_windows(history, truth[:3], subjects)


def test_nonfinite_predictions_cannot_silently_drop_origins():
    history, truth, subjects = windows()
    with pytest.raises(ValueError, match="finite"):
        evaluate(lambda x: np.full((len(x), 24), np.nan), history, truth, subjects)


def test_person_bootstrap_preserves_paired_difference_and_single_person_limit():
    _, _, subjects = windows()
    left = np.array([1., 2., 3., 4.])
    result = bootstrap_difference(left, left + 2, subjects, repeats=100)
    assert result["right_minus_left"] == 2
    assert result["ci95"] == [2, 2]
    assert result["people"] == 3
    single = bootstrap_difference(left[:2], left[:2] + 2, subjects[:2])
    assert single["ci95"] is None
