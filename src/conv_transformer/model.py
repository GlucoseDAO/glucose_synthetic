#!/usr/bin/env python3
"""ConvTransformer architecture: multi-scale temporal convolution stem, compact encoder, last-plus-mean head.

Torch-only on purpose, like every ``*_model.py`` in this repository, so a checkpoint can be
reloaded without the training stack. The stem has three variants and the encoder two, so
that one family holds the whole comparison the design document asks for:

* ``stem="multiscale"`` -- the arm. Two residual blocks; in each, parallel **depthwise**
  temporal convolutions at several kernel widths run over the 96 latent features, their
  outputs are concatenated and mixed back to the latent width by a width-one convolution,
  GELU and dropout. Left padding keeps every block strictly causal within the window and
  stride one keeps every timestamp. Dilation is 1 in the first block and 2 in the second.
* ``stem="pointwise"`` -- the control. The same two blocks, the same branch count, the same
  mixing, nonlinearity and dropout, but every temporal kernel has width one, so nothing
  reads a neighbouring timestamp. The parameter difference against the arm is exactly
  ``2 * n_branches_total_extra_taps * d_model`` weights (see ``stem_parameter_delta``).
* ``stem="none"`` -- the plain-transformer reference: projection, position, encoder, head.
* ``encoder="none"`` -- the CNN-only diagnostic: the stem feeds the head directly.

Kernel widths default to ``(3, 7, 13, 37)``: 10, 30, 60 and 180 minutes of span at
5-minute spacing. The wide branch is the 2025-2026 large-kernel finding (ModernTCN,
ConvTimeNet) added to the original three; ``kernel_sizes`` is a constructor argument so a
kernel-set ablation is one flag away.

Two further mechanisms exist for the long-context conditional arms of wave 27 and are
**inert unless an arm asks for them**, so that every past-only 24 h row keeps the parameter
count and the arithmetic it was recorded with:

* ``announced_channels`` -- the indices of the covariate channels the model is told over the
  forecast horizon as well as over the past: a planned meal, a planned bolus, a programmed
  basal rate. They arrive as a second ``(B, horizon, C)`` argument to :meth:`forward`, are
  embedded with their own projection and their own "how far ahead" position features, and
  are appended to the encoder's token sequence, where the past tokens attend to them. They
  never reach the head directly, so the forecast is still read off the history; what the
  announcement changes is what the history's own tokens are allowed to know. Empty is the
  default and adds no parameters at all.
* ``min_input_steps`` -- the shortest history this model is required to forecast from. The
  live board asks for origins where the full context does not exist: at 24 h of history
  almost every origin has one, at 48 h about a fifth do not, and an origin without a full
  window falls back to persistence in ``metabonet submit``, which is a far worse forecast
  than a model reading half a window. When this is set the model learns the ragged case
  directly: each training window's history is truncated at random to a length between
  ``min_input_steps`` and the full context, and at inference a history that is short is
  passed in left-padded with NaN. Padding is masked out of the stem, out of attention and
  out of the mean the head pools, so a left-padded short window and the short window on its
  own produce the same forecast to floating-point tolerance --
  ``tests/test_conv_transformer.py`` pins that equality.
* ``ragged_crop="batch"`` -- how the random truncation above is drawn in training. The
  default, ``"window"``, draws a length per window and masks the rest, so every batch still
  computes the full context: at 96 h with a 24 h floor about 37 per cent of the history tokens
  were masked padding. ``"batch"`` draws one length per batch and slices the history to it,
  rounded up to a multiple of 64 with the extra steps masked. Positions are indexed by lag and
  padding is zeroed and masked everywhere, so each window computes what it would at the full
  length; only the draws are shared within a batch. Inference never crops.
* ``gap_covariates`` -- channel indices (basal, bolus, carbs) a gap-mode model reads over the
  whole known block, inside the hidden span as well as after it, because the annual file keeps
  them there. Each block step becomes a token carrying the post-gap glucose where it is given
  and these channels where they are given; a step with neither is masked, so a forecast-mode
  window, whose block is empty, reads exactly what it read before. The projection starts at
  zero, which is what lets a run trained without it warm-start from its checkpoint
  (:meth:`ConvTransformerModel.load_initial_state`).
* ``history_patch`` -- steps of history per encoder token after the stem. One (the default) is a
  token every five minutes, so attention cost grows with the square of the history: on an RTX 4090
  a step took 62 ms at 96 h, 141 ms at 7 days and 391 ms at 14 days. With ``history_patch=P`` the
  stem still runs at five-minute resolution, then each run of ``P`` steps, counted back from the
  origin, is projected to one token whose position is its lag in patches. A history that is not a
  multiple of ``P`` is padded on the left, so patches always end at the origin and a left-padded
  short window still computes what the short window alone does. A patch is padding only when every
  step in it is. This is a new architecture: its weights do not load into an unpatched model.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

STEM_KINDS: tuple[str, ...] = ("none", "pointwise", "multiscale")
RAGGED_CROPS: tuple[str, ...] = ("window", "batch")
#: A batch-shared crop is rounded up to this many steps, so the encoder sees few distinct lengths.
CROP_MULTIPLE: int = 64
ENCODER_KINDS: tuple[str, ...] = ("transformer", "none")
DEFAULT_KERNEL_SIZES: tuple[int, ...] = (3, 7, 13, 37)


def sinusoidal_table(d_model: int, max_len: int) -> torch.Tensor:
    """``(max_len, d_model)`` sinusoidal features indexed by an integer distance in samples.

    Shared by the two position schemes below so that "five steps away" is the same vector
    whichever direction it is away in; which direction it is, is carried by a separate
    learned marker on the announced tokens rather than by the table.
    """
    pe = torch.zeros(max_len, d_model)
    pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
    return pe


class LagPositionalEncoding(nn.Module):
    """Fixed sinusoidal features indexed by lag to the forecast origin.

    Position zero is the most recent sample. Indexing by lag rather than by absolute
    position keeps "how old is this pattern" the same quantity at 24 h and at 48 h, so the
    table needs no new entries when the history grows.
    """

    def __init__(self, d_model: int, max_len: int) -> None:
        super().__init__()
        self.register_buffer("pe", sinusoidal_table(d_model, max_len), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, D). The last timestamp gets lag 0."""
        t = x.size(1)
        return x + self.pe[:t].flip(0).unsqueeze(0)


class LeadPositionalEncoding(nn.Module):
    """Fixed sinusoidal features indexed by how far ahead of the origin a step is.

    The first forecast step is five minutes after the origin and gets index one, so no
    announced token ever carries the lag-zero vector that belongs to the origin itself.
    """

    def __init__(self, d_model: int, max_len: int) -> None:
        super().__init__()
        self.register_buffer("pe", sinusoidal_table(d_model, max_len + 1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, H, D). Step i (zero-based) gets lead i + 1."""
        h = x.size(1)
        return x + self.pe[1 : h + 1].unsqueeze(0)


class TemporalStemBlock(nn.Module):
    """One residual block: LayerNorm, parallel causal depthwise convolutions, mix, GELU, dropout, add.

    ``kernel_sizes`` of all ones is the pointwise control. Left padding of
    ``(k - 1) * dilation`` makes every output depend only on the current and earlier
    timestamps; no normalisation mixes statistics across time inside the block, so the
    causality test in the suite is a property of the block and not of the data.

    ``pad_mask`` marks timestamps that are not readings at all -- the left padding of a
    history shorter than the context. Those positions are zeroed after the normalisation
    and again after the residual add, which is what makes a padded window and the short
    window it pads identical: the convolution's own ``F.pad`` also contributes zeros, so
    the two cases put the same numbers in front of the same filters.
    """

    def __init__(
        self,
        d_model: int,
        kernel_sizes: Sequence[int],
        dilation: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if not kernel_sizes:
            raise ValueError("a stem block needs at least one branch")
        if any(k < 1 for k in kernel_sizes):
            raise ValueError(f"kernel sizes must be >= 1, got {tuple(kernel_sizes)}")
        self.kernel_sizes = tuple(int(k) for k in kernel_sizes)
        self.dilation = int(dilation)
        self.norm = nn.LayerNorm(d_model)
        self.branches = nn.ModuleList(
            [
                nn.Conv1d(d_model, d_model, kernel_size=k, dilation=self.dilation, groups=d_model)
                for k in self.kernel_sizes
            ]
        )
        self.mix = nn.Conv1d(d_model * len(self.kernel_sizes), d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        """x: (B, T, D) -> (B, T, D). ``pad_mask``: (B, T) True where there is no reading."""
        h = self.norm(x)
        if pad_mask is not None:
            h = h.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        h = h.transpose(1, 2)  # (B, D, T)
        outs = []
        for k, conv in zip(self.kernel_sizes, self.branches, strict=True):
            pad = (k - 1) * self.dilation
            outs.append(conv(F.pad(h, (pad, 0))))
        mixed = self.mix(torch.cat(outs, dim=1))
        mixed = self.dropout(F.gelu(mixed)).transpose(1, 2)
        out = x + mixed
        if pad_mask is not None:
            out = out.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        return out


class ConvTransformerModel(nn.Module):
    """Input ``(B, T, 4)`` scaled glucose, basal, bolus, carbs; output ``(B, horizon)`` scaled glucose.

    Index zero of the output is five minutes after the origin. The head reads the last
    encoded token concatenated with the mean over all tokens, so its size does not depend
    on ``T`` and the same head serves the 24 h and 48 h experiments.

    A step of the history whose channels are NaN is not a reading but padding, and is
    excluded from the stem, from attention and from the mean. Only a left prefix may be
    padding -- the origin itself is always a reading -- and the module docstring says why
    the arms that need it ask for it.
    """

    def __init__(
        self,
        n_time_steps: int,
        n_features: int = 4,
        d_model: int = 96,
        n_heads: int = 4,
        ff_units: int = 384,
        n_blocks: int = 3,
        prediction_horizon: int = 24,
        dropout: float = 0.1,
        stem: str = "multiscale",
        encoder: str = "transformer",
        kernel_sizes: Sequence[int] = DEFAULT_KERNEL_SIZES,
        stem_blocks: int = 2,
        announced_channels: Sequence[int] = (),
        min_input_steps: int = 0,
        post_gap_steps: int = 0,
        gap_steps: int = 48,
        ragged_crop: str = "window",
        gap_covariates: Sequence[int] = (),
        history_patch: int = 1,
    ) -> None:
        super().__init__()
        if stem not in STEM_KINDS:
            raise ValueError(f"stem must be one of {STEM_KINDS}, got {stem!r}")
        if encoder not in ENCODER_KINDS:
            raise ValueError(f"encoder must be one of {ENCODER_KINDS}, got {encoder!r}")
        if d_model % n_heads:
            raise ValueError(f"d_model {d_model} must be divisible by n_heads {n_heads}")
        self.n_time_steps = int(n_time_steps)
        self.n_features = int(n_features)
        self.d_model = int(d_model)
        self.stem_kind = stem
        self.encoder_kind = encoder
        self.kernel_sizes = tuple(int(k) for k in kernel_sizes)
        self.prediction_horizon = int(prediction_horizon)

        announced = tuple(int(c) for c in announced_channels)
        if len(set(announced)) != len(announced):
            raise ValueError(f"announced_channels must be distinct, got {announced}")
        if any(c < 0 or c >= self.n_features for c in announced):
            raise ValueError(
                f"announced_channels {announced} are not channels of a "
                f"{self.n_features}-channel window"
            )
        if 0 in announced:
            # Channel zero is glucose, which is the forecast target. Announcing it is
            # reading the answer, and the window dataset refuses it too.
            raise ValueError("announced_channels may not contain channel 0, the forecast target")
        self.announced_channels = announced

        self.min_input_steps = int(min_input_steps)
        if self.min_input_steps < 0 or self.min_input_steps > self.n_time_steps:
            raise ValueError(
                f"min_input_steps must be between 0 and n_time_steps {self.n_time_steps}, "
                f"got {min_input_steps}"
            )
        if ragged_crop not in RAGGED_CROPS:
            raise ValueError(f"ragged_crop must be one of {RAGGED_CROPS}, got {ragged_crop!r}")
        self.ragged_crop = ragged_crop

        self.project = nn.Linear(self.n_features, self.d_model)
        self.history_patch = int(history_patch)
        if self.history_patch < 1 or self.history_patch > self.n_time_steps:
            raise ValueError(f"history_patch must be between 1 and n_time_steps, got {history_patch}")
        self.patch_project = (nn.Linear(self.history_patch * self.d_model, self.d_model)
                              if self.history_patch > 1 else None)

        if stem == "none":
            self.stem = nn.ModuleList()
        else:
            sizes = self.kernel_sizes if stem == "multiscale" else tuple(1 for _ in self.kernel_sizes)
            self.stem = nn.ModuleList(
                [
                    TemporalStemBlock(self.d_model, sizes, dilation=2**i, dropout=dropout)
                    for i in range(int(stem_blocks))
                ]
            )

        self.pos = LagPositionalEncoding(self.d_model, max_len=self.n_time_steps)

        if self.announced_channels:
            # Value and an explicit was-it-given indicator per announced channel. The
            # indicator is why nothing here has to invent a number for a step nobody
            # announced: the value is zeroed and the indicator says so.
            self.future_project = nn.Linear(2 * len(self.announced_channels), self.d_model)
            self.future_marker = nn.Parameter(torch.zeros(self.d_model))
            self.lead = LeadPositionalEncoding(self.d_model, max_len=self.prediction_horizon)
        else:
            self.future_project = None
            self.lead = None

        # C55 gap mode: the glucose observed after a hidden span of ``gap_steps`` is a second
        # stream of tokens, its own projection and marker, placed at its lead from the origin.
        # A forward-mode window leaves it unread: its tokens are masked out of attention.
        self.post_gap_steps, self.gap_steps = int(post_gap_steps), int(gap_steps)
        if self.post_gap_steps < 0 or (self.post_gap_steps and self.gap_steps < self.prediction_horizon):
            raise ValueError("post_gap_steps must be non-negative and the gap must cover the horizon")
        if self.post_gap_steps and encoder != "transformer":
            # Without attention the appended tokens never reach the history the head reads.
            raise ValueError("gap mode needs the transformer encoder; the post-gap tokens are read by attention")
        if self.post_gap_steps:
            self.postgap_project = nn.Linear(2, self.d_model)
            self.postgap_marker = nn.Parameter(torch.zeros(self.d_model))
            self.register_buffer("postgap_pe", sinusoidal_table(self.d_model, self.gap_steps + self.post_gap_steps + 1),
                                 persistent=False)
        else:
            self.postgap_project = None
        gap_cov = tuple(int(c) for c in gap_covariates)
        if gap_cov and not self.post_gap_steps:
            raise ValueError("gap_covariates need gap mode (post_gap_steps > 0)")
        if 0 in gap_cov or any(c < 0 or c >= self.n_features for c in gap_cov) or len(set(gap_cov)) != len(gap_cov):
            raise ValueError(f"gap_covariates {gap_cov} must be distinct covariate channels, never glucose")
        self.gap_covariates = gap_cov
        if gap_cov:
            # Zero at the start, so the tokens of a warm-started parent are unchanged until training moves it.
            self.gapcov_project = nn.Linear(2 * len(gap_cov), self.d_model)
            nn.init.zeros_(self.gapcov_project.weight)
            nn.init.zeros_(self.gapcov_project.bias)
        else:
            self.gapcov_project = None

        if encoder == "transformer":
            layer = nn.TransformerEncoderLayer(
                d_model=self.d_model,
                nhead=n_heads,
                dim_feedforward=ff_units,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=int(n_blocks), enable_nested_tensor=False)
            self.final_norm = nn.LayerNorm(self.d_model)
        else:
            self.encoder = None
            self.final_norm = nn.LayerNorm(self.d_model)

        self.head = nn.Sequential(
            nn.Linear(2 * self.d_model, self.d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.d_model, self.prediction_horizon),
        )

    # ---- the history, the announcement, and what is padding -------------------------------
    def history_pad_mask(self, x: torch.Tensor) -> torch.Tensor | None:
        """``(B, T)`` True where a history step is padding rather than a reading, or None.

        Padding is carried as NaN, which is this repository's convention for "no reading"
        and is what ``metabonet submit`` writes in front of a history shorter than the
        context. During training with ``min_input_steps`` set, a further random left
        prefix is masked per window, so the model meets the ragged case it will be scored
        on rather than only the full one.

        ``min_input_steps`` of zero returns ``None`` **without looking at the data**, and
        that is deliberate on two counts. It keeps every past-only arm on exactly the
        tensors and the attention kernel it was recorded with, and it keeps the decision
        off the device: asking whether this particular batch happens to contain a NaN
        costs a GPU-to-CPU synchronisation on every forward and makes the shape of the
        graph depend on the data, which is the pair of things a compiled training step
        cannot afford. An arm that expects ragged histories declares it in its recipe.
        """
        if not self.min_input_steps:
            return None
        pad = ~torch.isfinite(x).all(dim=-1)
        if self.training and self.ragged_crop == "window":
            batch, steps = x.shape[0], x.shape[1]
            keep = torch.randint(
                self.min_input_steps, steps + 1, (batch, 1), device=x.device
            )
            positions = torch.arange(steps, device=x.device).unsqueeze(0)
            pad = pad | (positions < steps - keep)
        return pad

    def crop_batch(self, x: torch.Tensor) -> tuple[torch.Tensor, int]:
        """Training with ``ragged_crop="batch"``: one history length for the whole batch.

        Returns the history sliced to that length rounded up to :data:`CROP_MULTIPLE`, and how
        many leading steps of the slice are rounding rather than history (masked as padding).
        The draw uses the CPU generator, so it costs no device synchronisation.
        """
        steps = x.size(1)
        if not (self.training and self.min_input_steps and self.ragged_crop == "batch"):
            return x, 0
        keep = int(torch.randint(self.min_input_steps, steps + 1, (1,)).item())
        crop = min(steps, -(-keep // CROP_MULTIPLE) * CROP_MULTIPLE)
        return x[:, steps - crop:], crop - keep

    def patch_history(self, h: torch.Tensor, pad: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """``(B, T, D)`` stem output -> ``(B, ceil(T / P), D)`` patch tokens, and the patch padding mask.

        Patches are counted back from the origin; a history that is not a multiple of ``P`` gets
        padding steps on the left, which are zero like every other padding step.
        """
        size = self.history_patch
        batch, steps, width = h.shape
        extra = (-steps) % size
        if extra:
            h = F.pad(h, (0, 0, extra, 0))
            lead = torch.arange(steps + extra, device=h.device) < extra
            pad = lead.unsqueeze(0).expand(batch, -1) if pad is None else torch.cat(
                [torch.ones(batch, extra, dtype=torch.bool, device=h.device), pad], dim=1)
        h = self.patch_project(h.reshape(batch, (steps + extra) // size, size * width))
        if pad is not None:
            pad = pad.reshape(batch, -1, size).all(dim=-1)
            h = h.masked_fill(pad.unsqueeze(-1), 0.0)
        return h, pad

    def embed_announced(self, future: torch.Tensor) -> torch.Tensor:
        """``(B, H, C)`` announced block -> ``(B, H, D)`` tokens.

        The block keeps the window's own channel layout and holds NaN wherever nothing was
        announced, which is what :class:`common.data.multichannel.MultichannelWindowDataset`
        yields and what ``metabonet submit`` rebuilds at inference.
        """
        if self.future_project is None or self.lead is None:
            raise ValueError(
                "this ConvTransformer was built past-only (announced_channels is empty) and "
                "cannot be handed an announced-future block; rebuild it from a run whose "
                "metadata names --future-channels"
            )
        if future.dim() != 3 or future.size(-1) != self.n_features:
            raise ValueError(
                f"Expected (batch, horizon, {self.n_features}) announced block, "
                f"got {tuple(future.shape)}"
            )
        if future.size(1) != self.prediction_horizon and future.size(1) != self.block_steps:
            raise ValueError(
                f"the announced block covers {future.size(1)} steps but the head forecasts "
                f"{self.prediction_horizon}"
            )
        # A gap-mode block runs past the horizon; announcements are read over the horizon only.
        values = future[:, :self.prediction_horizon][..., list(self.announced_channels)]
        given = torch.isfinite(values).to(values.dtype)
        values = torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        tokens = self.future_project(torch.cat([values, given], dim=-1)) + self.future_marker
        return self.lead(tokens)

    @property
    def block_steps(self) -> int:
        """Steps of the known-future block a gap-mode model reads: the gap and what follows it."""
        return self.gap_steps + self.post_gap_steps if self.post_gap_steps else self.prediction_horizon

    def embed_post_gap(self, future: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(B, gap + post, C)`` block -> ``(B, post, D)`` tokens and ``(B, post)`` True where not given."""
        values = future[:, self.gap_steps:self.gap_steps + self.post_gap_steps, 0:1]
        given = torch.isfinite(values).to(values.dtype)
        tokens = self.postgap_project(torch.cat([torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0),
                                                  given], dim=-1)) + self.postgap_marker
        lead = self.postgap_pe[self.gap_steps + 1:self.gap_steps + self.post_gap_steps + 1]
        return tokens + lead.unsqueeze(0), given.squeeze(-1) == 0

    def embed_gap_block(self, future: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(B, gap + post, C)`` block -> one token per block step and ``(B, gap + post)`` True where empty.

        A step after the span carries the post-gap glucose exactly as :meth:`embed_post_gap` does,
        plus the gap covariates; a step inside the span carries the covariates alone, its glucose
        forced to "not given" whatever the caller put there.
        """
        span = self.gap_steps + self.post_gap_steps
        glucose = future[:, :span, 0:1].clone()
        glucose[:, :self.gap_steps] = float("nan")
        g_given = torch.isfinite(glucose).to(glucose.dtype)
        tokens = self.postgap_project(torch.cat([torch.nan_to_num(glucose, nan=0.0, posinf=0.0, neginf=0.0),
                                                 g_given], dim=-1)) + self.postgap_marker
        cov = future[:, :span][..., list(self.gap_covariates)]
        c_given = torch.isfinite(cov).to(cov.dtype)
        tokens = tokens + self.gapcov_project(torch.cat([torch.nan_to_num(cov, nan=0.0, posinf=0.0, neginf=0.0),
                                                         c_given], dim=-1))
        empty = (g_given.squeeze(-1) == 0) & (c_given.sum(dim=-1) == 0)
        return tokens + self.postgap_pe[1:span + 1].unsqueeze(0), empty

    def load_initial_state(self, state, source) -> None:
        """Warm start (``--init-from``). A parent trained before ``gap_covariates`` lacks only the
        zero-initialised ``gapcov_project``, which keeps its zeros; every other tensor loads strictly."""
        mine = self.state_dict()
        new = {k for k in mine if k.startswith("gapcov_project.")}
        absent = new - set(state)
        if absent and absent != new:
            raise KeyError(f"{source} holds part of gapcov_project: {sorted(new - absent)}")
        if absent:
            state = {**state, **{k: mine[k] for k in absent}}
            print(f"  Warm start: {source} predates the in-gap covariates; gapcov_project starts at zero", flush=True)
        self.load_state_dict(state, strict=True)

    def encode(self, x: torch.Tensor, future: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """(B, T, F) -> (B, T, D) encoded history, plus the padding mask that produced it.

        The announced tokens are appended to the encoder's sequence and dropped again
        afterwards: they are context the history attends to, not positions the head reads.
        """
        if x.dim() != 3 or x.size(-1) != self.n_features:
            raise ValueError(f"Expected (batch, time, {self.n_features}) input, got {tuple(x.shape)}")
        x, rounding = self.crop_batch(x)
        pad = self.history_pad_mask(x)
        if rounding:
            pad = pad | (torch.arange(x.size(1), device=x.device) < rounding).unsqueeze(0)
        h = self.project(torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0))
        if pad is not None:
            h = h.masked_fill(pad.unsqueeze(-1), 0.0)
        for block in self.stem:
            h = block(h, pad)
        if self.patch_project is not None:
            h, pad = self.patch_history(h, pad)
        h = self.pos(h)
        steps = h.size(1)
        hidden_tokens = None
        if future is not None and self.announced_channels:
            h = torch.cat([h, self.embed_announced(future)], dim=1)
        if future is not None and self.post_gap_steps and future.size(1) >= self.block_steps:
            tokens, hidden_tokens = (self.embed_gap_block(future) if self.gap_covariates
                                     else self.embed_post_gap(future))
            h = torch.cat([h, tokens], dim=1)
        if future is not None and not self.announced_channels and not self.post_gap_steps:
            raise ValueError(
                "this ConvTransformer was built past-only (announced_channels is empty) and "
                "cannot be handed an announced-future block; rebuild it from a run whose "
                "metadata names --future-channels"
            )
        if future is None and self.announced_channels:
            raise ValueError(
                "this ConvTransformer was built with announced-future channels and was "
                "called without the announced block; the caller dropped it"
            )
        if self.encoder is not None:
            key_padding = None
            if pad is not None or hidden_tokens is not None:
                history = pad if pad is not None else torch.zeros(h.size(0), steps, dtype=torch.bool,
                                                                    device=h.device)
                tail = h.size(1) - steps - (hidden_tokens.size(1) if hidden_tokens is not None else 0)
                parts = [history, torch.zeros(h.size(0), tail, dtype=torch.bool, device=h.device)]
                if hidden_tokens is not None:
                    parts.append(hidden_tokens)
                key_padding = torch.cat(parts, dim=1)
            h = self.encoder(h, src_key_padding_mask=key_padding)
        return self.final_norm(h[:, :steps]), pad

    def forward(self, x: torch.Tensor, future: torch.Tensor | None = None) -> torch.Tensor:
        h, pad = self.encode(x, future)
        if pad is None:
            pooled = torch.cat([h[:, -1, :], h.mean(dim=1)], dim=-1)
        else:
            # The mean is over the readings only. Padding sits on the left, so the last
            # token is a reading in every window and needs no such care.
            keep = (~pad).unsqueeze(-1).to(h.dtype)
            pooled = torch.cat(
                [h[:, -1, :], (h * keep).sum(dim=1) / keep.sum(dim=1).clamp(min=1.0)], dim=-1
            )
        return self.head(pooled)

    # ---- bookkeeping the ledger row asks for ---------------------------------------------
    def stem_receptive_field(self) -> int:
        """Samples of history the stem alone can reach at the last timestamp."""
        rf = 1
        for block in self.stem:
            rf += (max(block.kernel_sizes) - 1) * block.dilation
        return rf

    def stem_parameter_delta(self) -> int:
        """Parameters this stem carries beyond the pointwise control with the same branch layout."""
        if self.stem_kind != "multiscale":
            return 0
        return sum(self.d_model * (k - 1) for k in self.kernel_sizes) * len(self.stem)

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
