#!/usr/bin/env python3
"""Parameterized multichannel sliding-window dataset ``(x, y)``.

Windows end at the forecast origin and that is the default, because every one of
the rows on our leaderboard was produced that way and a row that saw past the
origin is not comparable to one that did not.

``known_future_channels`` is the exception, and it is off unless an arm names its
channels. It is code item C9 of the execution plan: the competition permits a
model to condition on inputs the user genuinely knows before the fact -- the
toolkit README names "planned insulin doses or announced carbs" -- and asks only
that the submission declare it. When an arm names channels, ``__getitem__``
yields a third tensor holding what those channels do over the horizon. Every
other channel of that block, **the forecast target included**, is NaN, so a model
that indexes the wrong column gets missingness rather than the answer; that is
deliberate, and ``tests/test_future_windows.py`` is where it is enforced.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import polars as pl
import torch
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import Dataset

from common.data.columns import TARGET_CHANNEL


class MultichannelWindowDataset(Dataset):
    """Lazy sliding-window dataset: ``x`` is ``(input_steps, C)``, ``y`` is ``(horizon,)``.

    Stores only scaled per-series arrays; windows are sliced in ``__getitem__``.
    Target channel (default ``glucose``) is always the forecast target.
    """

    def __init__(
        self,
        df: pl.DataFrame,
        input_steps: int,
        horizon: int,
        channels: Sequence[str],
        *,
        scalers: Mapping[str, MinMaxScaler] | None = None,
        fit_scalers: bool = False,
        window_stride: int = 1,
        target_channel: str = TARGET_CHANNEL,
        known_future_channels: Sequence[str] = (),
    ) -> None:
        if not channels:
            raise ValueError("channels must be non-empty")
        if target_channel not in channels:
            raise ValueError(
                f"target_channel {target_channel!r} must be one of {list(channels)}"
            )
        if window_stride < 1:
            raise ValueError(f"window_stride must be >= 1, got {window_stride}")

        known = tuple(known_future_channels)
        unknown = [c for c in known if c not in channels]
        if unknown:
            raise ValueError(
                f"known_future_channels {unknown} are not among the window's "
                f"channels {list(channels)}"
            )
        if target_channel in known:
            # Announcing the target over the horizon is reading the answer. No
            # arm may ask for it, whatever it writes in its recipe.
            raise ValueError(
                f"known_future_channels may not contain the target channel "
                f"{target_channel!r}: that is the value being forecast"
            )
        self.known_future_channels = known

        self.input_steps = input_steps
        self.horizon = horizon
        self.channels = tuple(channels)
        self.target_channel = target_channel
        self.window_stride = window_stride
        window_len = input_steps + horizon

        missing = [c for c in self.channels if c not in df.columns]
        if missing:
            raise ValueError(f"DataFrame missing required columns: {missing}")

        raw_by_channel: dict[str, list[np.ndarray]] = {c: [] for c in self.channels}
        uids: list = []
        sgroups: list[str] = []
        for (uid_val,), grp in df.sort(["unique_id", "ds"]).group_by(
            ["unique_id"], maintain_order=True
        ):
            uids.append(uid_val)
            sgroups.append(grp["study_group"][0])
            for channel in self.channels:
                raw_by_channel[channel].append(grp[channel].to_numpy())

        # The backstop for a fabricated target. `common.data.loading.impute_and_sort` drops a
        # series with no reading in the target channel, so nothing should reach here with a
        # non-positive one -- but it did reach the 250,000-window covariate screen, and from
        # there four scored rows, because the training loss clamps its denominator rather than
        # refusing. Raise on the raw values, before scaling folds zero into whatever the
        # min-max range makes of it, since after scaling the defect is unrecognisable.
        # Only non-positive values are caught, not every non-finite one. NaN is a deliberate
        # convention in this repo for "no reading" -- `glucofm.windows` carries gaps as NaN so
        # its front end can derive an observation mask, and the shared fixtures write them the
        # same way -- and in polars NaN is a value rather than a null, so `fill_null` never
        # touches it. Whether a NaN target should reach this dataset at all is a separate
        # question from the one below; the corpus itself holds none (0 NaN against 21,459,883
        # nulls in 132,772,529 rows), so nothing here turns on it today.
        bad = sum(int((series <= 0).sum()) for series in raw_by_channel[target_channel])
        if bad:
            raise ValueError(
                f"the {target_channel} channel holds {bad:,} non-positive values, which are not "
                f"readings: a relative-error objective divides by the target, and a zero there "
                f"trains the model towards a value no patient can have. This should have been "
                f"dropped upstream -- check that the frame came through "
                f"common.data.loading.impute_and_sort with drop_if_all_null naming "
                f"{target_channel!r}"
            )

        fitted: dict[str, MinMaxScaler] = {}
        if fit_scalers or scalers is None:
            for channel in self.channels:
                all_vals = np.concatenate(raw_by_channel[channel]).reshape(-1, 1)
                fitted[channel] = MinMaxScaler().fit(all_vals)
        else:
            for channel in self.channels:
                if channel not in scalers:
                    raise ValueError(f"Missing scaler for channel {channel!r}")
                fitted[channel] = scalers[channel]

        for channel, scaler in fitted.items():
            setattr(self, f"scaler_{channel}", scaler)

        self._series: dict[str, list[np.ndarray]] = {c: [] for c in self.channels}
        self._index: list[tuple[int, int]] = []
        self.series_ids: list = []
        self.study_groups: list[str] = []

        n_skipped = 0
        n_series = len(uids)
        for i in range(n_series):
            scaled: dict[str, np.ndarray] = {}
            for channel in self.channels:
                raw = raw_by_channel[channel][i]
                scaled[channel] = (
                    fitted[channel]
                    .transform(raw.reshape(-1, 1))
                    .ravel()
                    .astype(np.float32)
                )
                self._series[channel].append(scaled[channel])

            n_windows = len(scaled[target_channel]) - window_len + 1
            if n_windows <= 0:
                n_skipped += 1
                continue
            for start in range(0, n_windows, window_stride):
                self._index.append((i, start))
                self.series_ids.append(uids[i])
                self.study_groups.append(sgroups[i])

        if n_skipped > 0:
            print(
                f"  Note: Skipped {n_skipped} series/segments shorter than "
                f"{window_len} steps."
            )

        # Backward-compatible aliases used by older GluMind/SugarOne code paths.
        if "glucose" in self._series:
            self._series_g = self._series["glucose"]
        if "hr" in self._series:
            self._series_h = self._series["hr"]
        if "steps" in self._series:
            self._series_s = self._series["steps"]
        if "basal" in self._series:
            self._series_b = self._series["basal"]
        if "bolus" in self._series:
            self._series_bo = self._series["bolus"]
        if "carbs" in self._series:
            self._series_c = self._series["carbs"]

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        series_idx, start = self._index[idx]
        end = start + self.input_steps
        stacks = [self._series[c][series_idx][start:end] for c in self.channels]
        x = np.stack(stacks, axis=-1)
        y = self._series[self.target_channel][series_idx][end : end + self.horizon]
        if not self.known_future_channels:
            # The default, and byte-identical to what every recorded row saw.
            return torch.from_numpy(x), torch.from_numpy(y)
        return torch.from_numpy(x), torch.from_numpy(y), self._future_block(series_idx, end)

    def _future_block(self, series_idx: int, end: int) -> torch.Tensor:
        """``(horizon, C)``: the announced channels over the horizon, NaN elsewhere.

        The block keeps the **same channel layout as** ``x`` so a model indexes it
        with the channel numbers it already uses, rather than carrying a second
        mapping that could drift out of step with the first. Channels nobody
        announced are NaN over their whole length, which is what every consumer
        here reads as "not given": CITRAS-FM masks a wholly-NaN feature channel
        out (``feat_pad_mask``) and its embedding appends an explicit
        is-missing indicator, and t0's library encodes NaN as MISSING.
        """
        block = np.full((self.horizon, len(self.channels)), np.nan, dtype=np.float32)
        for position, channel in enumerate(self.channels):
            if channel in self.known_future_channels:
                series = self._series[channel][series_idx]
                block[:, position] = series[end : end + self.horizon]
        return torch.from_numpy(block)
