"""Unit tests for sliding-window datasets under ``common.data``."""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest
import torch

from common.data import MultichannelWindowDataset, SugarOneWindowDataset


def _sugar_one_df(n_rows_per_series: dict[str, int]) -> pl.DataFrame:
    rows = []
    for uid, n in n_rows_per_series.items():
        for i in range(n):
            rows.append(
                {
                    "unique_id": uid,
                    "ds": i,
                    "glucose": 100.0 + i,
                    "basal": 1.0,
                    "bolus": 2.0 if i % 5 == 0 else 0.0,
                    "carbs": 10.0 if i % 7 == 0 else 0.0,
                    "study_group": "T1DM",
                }
            )
    return pl.DataFrame(rows)


def test_sugar_one_window_dataset_window_count() -> None:
    input_steps, horizon = 4, 2
    window_len = input_steps + horizon
    n_rows = 12
    df = _sugar_one_df({"a": n_rows})
    ds = SugarOneWindowDataset(df, input_steps, horizon, fit_scalers=True)
    assert len(ds) == n_rows - window_len + 1


def test_sugar_one_window_dataset_skips_short_series() -> None:
    input_steps, horizon = 8, 2
    window_len = input_steps + horizon
    df = _sugar_one_df({"short": 4, "long": 20})
    ds = SugarOneWindowDataset(df, input_steps, horizon, fit_scalers=True)
    assert len(ds) == 20 - window_len + 1
    assert "short" not in ds.series_ids


def test_sugar_one_window_dataset_getitem_shapes_and_scaling() -> None:
    input_steps, horizon = 4, 2
    df = _sugar_one_df({"a": 10})
    ds = SugarOneWindowDataset(df, input_steps, horizon, fit_scalers=True)
    x, y = ds[0]
    assert x.shape == (input_steps, 4)
    assert y.shape == (horizon,)
    assert x.min() >= 0.0 - 1e-6
    assert x.max() <= 1.0 + 1e-6


def test_sugar_one_window_dataset_reuses_scaler_not_refit() -> None:
    input_steps, horizon = 4, 2
    train_df = _sugar_one_df({"train": 10})
    val_df = _sugar_one_df({"val": 8})

    train_ds = SugarOneWindowDataset(train_df, input_steps, horizon, fit_scalers=True)
    val_ds = SugarOneWindowDataset(
        val_df,
        input_steps,
        horizon,
        scaler_glucose=train_ds.scaler_glucose,
        scaler_basal=train_ds.scaler_basal,
        scaler_bolus=train_ds.scaler_bolus,
        scaler_carbs=train_ds.scaler_carbs,
        fit_scalers=False,
    )
    assert val_ds.scaler_glucose is train_ds.scaler_glucose
    raw_val_glucose = val_df.sort(["unique_id", "ds"])["glucose"].to_numpy()
    expected = train_ds.scaler_glucose.transform(raw_val_glucose.reshape(-1, 1)).ravel()
    x0, _ = val_ds[0]
    assert x0[0, 0].item() == pytest.approx(float(expected[0]), abs=1e-5)


def test_sugar_one_window_stride_reduces_count() -> None:
    input_steps, horizon = 4, 2
    df = _sugar_one_df({"a": 20})
    full = SugarOneWindowDataset(df, input_steps, horizon, fit_scalers=True, window_stride=1)
    strided = SugarOneWindowDataset(df, input_steps, horizon, fit_scalers=True, window_stride=2)
    n_windows = 20 - (input_steps + horizon) + 1
    assert len(full) == n_windows
    assert len(strided) == len(range(0, n_windows, 2))


def test_window_stride_does_not_move_the_scalers() -> None:
    input_steps, horizon = 4, 2
    df = _sugar_one_df({"a": 60, "b": 45})
    full = SugarOneWindowDataset(df, input_steps, horizon, fit_scalers=True, window_stride=1)
    sparse = SugarOneWindowDataset(df, input_steps, horizon, fit_scalers=True, window_stride=16)

    assert len(sparse) < len(full)
    for channel in ("glucose", "basal", "bolus", "carbs"):
        a = getattr(full, f"scaler_{channel}")
        b = getattr(sparse, f"scaler_{channel}")
        np.testing.assert_array_equal(a.data_min_, b.data_min_)
        np.testing.assert_array_equal(a.data_max_, b.data_max_)


def test_multichannel_matches_sugar_one_wrapper() -> None:
    input_steps, horizon = 4, 2
    df = _sugar_one_df({"a": 12})
    wrapped = SugarOneWindowDataset(df, input_steps, horizon, fit_scalers=True)
    direct = MultichannelWindowDataset(
        df,
        input_steps,
        horizon,
        ("glucose", "basal", "bolus", "carbs"),
        scalers={
            "glucose": wrapped.scaler_glucose,
            "basal": wrapped.scaler_basal,
            "bolus": wrapped.scaler_bolus,
            "carbs": wrapped.scaler_carbs,
        },
        fit_scalers=False,
    )
    assert len(direct) == len(wrapped)
    x_w, y_w = wrapped[0]
    x_d, y_d = direct[0]
    assert torch.allclose(x_w, x_d)
    assert torch.allclose(y_w, y_d)


def test_train_script_reexports() -> None:
    from sugar_one.train_sugar_one import SugarOneWindowDataset as S

    assert S is SugarOneWindowDataset


def test_build_datasets_validates_at_its_own_stride_when_asked() -> None:
    """``val_window_stride`` densifies training without densifying validation.

    A stride-1 refit pass is an augmentation of the training pool; the validation
    set gains nothing from the same densification and costs hours an epoch to walk.
    The default must stay "same stride as training", because that is what every
    recorded row was validated on.
    """
    from sugar_one.train_sugar_one import build_datasets

    train_df = _sugar_one_df({"a": 60, "b": 60})
    val_df = _sugar_one_df({"c": 60})
    test_df = _sugar_one_df({"d": 60})

    same, same_val, same_test = build_datasets(
        train_df, val_df, test_df, input_steps=8, horizon=2, window_stride=6
    )
    dense, dense_val, dense_test = build_datasets(
        train_df, val_df, test_df, input_steps=8, horizon=2, window_stride=1,
        val_window_stride=6,
    )
    assert same_val is not None and dense_val is not None
    assert same_test is not None and dense_test is not None
    # Training got denser; validation and test stayed on the stride-6 grid.
    assert len(dense) > len(same)
    assert len(dense_val) == len(same_val)
    assert len(dense_test) == len(same_test)
