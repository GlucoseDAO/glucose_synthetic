"""Reference statistics must not manufacture observations or bridge gaps."""
import numpy as np

from synthetic.ai_readi_reference import band, daily_metrics, glucose_metrics


def test_glucose_pairs_respect_missing_values_gaps_and_sequence_boundaries():
    times = np.arange(600) * 300
    times[300:] += 300  # one missing timestamp
    glucose = np.where(np.arange(600) < 400, 100.0, 300.0)
    glucose[50] = np.nan
    sequences = np.where(np.arange(600) < 400, 1, 2)
    result = glucose_metrics(times, glucose, sequences)
    assert result["observed_readings"] == 599
    assert result["five_minute_pairs"] == 595
    assert result["mean_abs_step"] == 0  # the jump is at a sequence cut
    lookup = {t: i for i, t in enumerate(times)}
    expected = sum(t - 3600 in lookup and np.isfinite(glucose[i])
                   and np.isfinite(glucose[lookup[t - 3600]])
                   and sequences[i] == sequences[lookup[t - 3600]]
                   for i, t in enumerate(times))
    assert result["hourly_pairs"] == expected
    assert np.isclose(result["tir_70_180"], 100 * 399 / 599)


def test_daily_correlation_uses_only_adjacent_calendar_dates():
    days = np.array([0, 1, 10, 11, 12])
    means = np.array([100, 101, 140, 139, 138])
    result = daily_metrics(days, means)
    assert result["adjacent_day_pairs"] == 3
    expected = np.corrcoef([100, 140, 139], [101, 139, 138])[0, 1]
    assert np.isclose(result["daily_mean_lag1"], expected)
    assert np.isclose(result["within_person_daily_mean_sd"], means.std(ddof=1))
    assert "within_person_daily_mean_sd" not in daily_metrics(days[:2], means[:2])


def test_reference_band_weights_people_equally_and_exposes_no_data():
    result = band([100, 200, np.nan])  # two person summaries, regardless of row counts
    assert result["n"] == 2
    assert result["p50"] == 150
    assert result["p10"] == 110
    assert band([np.nan]) == {"n": 0}
