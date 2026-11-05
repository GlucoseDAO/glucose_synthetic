"""Stop a self-supervised pretrain the epoch its representation collapses.

Why this exists. W21.5 (the CF-JEPA forward-target pretrain, 2026-09-17) fell to about 8
effective dimensions of 96 by epoch 2 and ran the remaining 28 epochs, eight and a half
hours, on a dead representation. Its ledger row told the reader to check ``eff_rank`` at
epoch 2; nobody did, because a sentence in a table is not a tripwire. This module is the
tripwire: every pretrainer logs the effective rank of its latents each epoch and, when the
rank sits below a fraction of the width after a grace period, writes a ``COLLAPSED`` marker
into the run directory, keeps the checkpoints it has, and exits with code
``COLLAPSE_EXIT_CODE`` so SLURM shows the job as failed rather than as a long success.

The threshold is a fraction of the embedding width because the healthy band is
architecture-specific: the block-mask JEPA encoder held 19 to 21 of 96 (0.20 to 0.22),
its collapsed sibling sat at 7.6 (0.08). The default 0.15 is between the two with room on
both sides. Rank is the participation ratio of the latent covariance's eigenvalues, the
same ``collapse_metrics`` the JEPA pretrainers have logged since the start; ``latent_std``
is deliberately not the criterion, because W21.5 kept a per-coordinate spread of 0.48 while
rank-8 -- a low-rank latent spreads its few directions across every coordinate.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

#: Process exit code of a pretrain that stopped itself on collapse. Distinct from 1 (bad
#: arguments, missing files) so a launcher or a person can tell the two apart from squeue.
COLLAPSE_EXIT_CODE: int = 3
#: Marker written into the run directory. A consumer that finds it should refuse the encoder.
COLLAPSED_MARKER: str = "COLLAPSED"


@dataclass(frozen=True)
class CollapseStop:
    """When to stop, at or after ``from_epoch``: ``eff_rank < min_rank_fraction * width``
    (the rank-8 collapse of W21.5), or ``position_share > max_position_share`` (the
    position-only collapse the rank rule cannot see, added 2026-09-17).

    The second rule exists because the first was measured passing a dead encoder the same
    day it was written: the online-target SIGReg recipe with the per-window (temporal)
    test, run at W21.5's shape on the laptop, produced after one epoch a flattened rank of
    29 of 96 -- well above the 14.4 threshold -- with a position share of 0.9993 and a
    holdout prediction loss of 0.0003. The encoder had learnt to emit its positional table
    and ignore the glucose: 36 distinct vectors per window make a healthy-looking rank, a
    position-conditioned predictor reproduces them for free, and a test taken per window
    sees the same well-spread tokens every time. A healthy encoder sits far below the
    default 0.95 (an isotropic latent reads about 0; the collapsed W21.5-style latent read
    0.42 to 0.48), so the rule has room on both sides.

    ``min_rank_fraction`` of 0 disables the rank rule and ``max_position_share`` of 0
    disables the share rule; the metrics are logged either way.
    """

    min_rank_fraction: float = 0.15
    from_epoch: int = 2
    max_position_share: float = 0.95

    def enabled(self) -> bool:
        return self.min_rank_fraction > 0.0 or self.max_position_share > 0.0

    def threshold(self, width: int) -> float:
        return self.min_rank_fraction * width

    def tripped(self, eff_rank: float, width: int, epoch: int) -> bool:
        if self.min_rank_fraction <= 0.0 or epoch < self.from_epoch:
            return False
        return eff_rank == eff_rank and eff_rank < self.threshold(width)  # NaN never trips

    def tripped_position(self, position_share: float, epoch: int) -> bool:
        """The position-only rule; NaN never trips."""
        if self.max_position_share <= 0.0 or epoch < self.from_epoch:
            return False
        return position_share == position_share and position_share > self.max_position_share

    def message(self, eff_rank: float, width: int, epoch: int) -> str:
        return (
            f"COLLAPSE STOP at epoch {epoch}: eff_rank {eff_rank:.2f} of {width} is below "
            f"{self.threshold(width):.1f} ({self.min_rank_fraction:.2f} x width). The "
            "representation has collapsed to a few directions; the falling loss is the "
            "collapse, not learning. Checkpoints written so far are kept, a "
            f"{COLLAPSED_MARKER} marker is in the run directory, and the process exits "
            f"{COLLAPSE_EXIT_CODE}. Fix the regulariser and relaunch rather than resuming."
        )

    def position_message(self, position_share: float, eff_rank: float, width: int, epoch: int) -> str:
        return (
            f"COLLAPSE STOP at epoch {epoch}: position_share {position_share:.4f} is above "
            f"{self.max_position_share:.2f}. Patch position alone explains the latents: the "
            f"encoder emits its positional table and ignores the glucose, which is why its "
            f"flattened eff_rank ({eff_rank:.1f} of {width}) still looks healthy and its "
            "prediction loss is near zero. A per-window regulariser cannot see this; use the "
            f"batch placement (--sigreg-placement batch, or both). Checkpoints are kept, a {COLLAPSED_MARKER} "
            f"marker is in the run directory, and the process exits {COLLAPSE_EXIT_CODE}."
        )


def mark_collapsed(
    run_dir: Path,
    *,
    rule: CollapseStop,
    eff_rank: float,
    width: int,
    epoch: int,
    extra: dict | None = None,
) -> Path:
    """Write the ``COLLAPSED`` marker (JSON) and return its path."""
    payload = {
        "stopped_at_epoch": epoch,
        "eff_rank": eff_rank,
        "embed_dim": width,
        "threshold": rule.threshold(width),
        "rule": asdict(rule),
        "written_at": datetime.now(timezone.utc).isoformat(),
        **(extra or {}),
    }
    path = run_dir / COLLAPSED_MARKER
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def is_collapsed(run_dir: Path) -> bool:
    """True when a pretrain stopped itself on collapse in ``run_dir``."""
    return (Path(run_dir) / COLLAPSED_MARKER).is_file()


# ============================================================================
#  CONTENT RANK: the collapse the flattened rank cannot see
# ============================================================================

def content_collapse_metrics(latents) -> tuple[float, float]:
    """``(eff_rank_content, position_share)`` of per-patch latents ``(B, P, E)``.

    ``collapse_metrics`` flattens every token in the batch and takes the participation
    ratio of their covariance. That number has a blind spot the forward-target objective
    invites: an encoder whose output depends on the *patch position* alone -- the
    positional table plus a constant, with the glucose values ignored -- emits ``P``
    distinct vectors per window, identical across windows, so its flattened rank can
    read as high as ``P - 1`` while the representation carries nothing about the
    patient. That solution makes a position-conditioned predictor's loss zero, and a
    per-window (temporal) SIGReg test is satisfied by it too, because every window
    presents the same well-spread set of tokens. Only a statistic that compares windows
    *at the same position* can see it.

    So two numbers. ``position_share`` is the fraction of the total token variance that
    the per-position batch means account for: 0 when position carries nothing, 1 when
    position carries all of it, and it is the detector for the case above (a
    position-only encoder reads about 1; a synthetic one read 1.000 while its flattened
    rank read 25 of 96). ``eff_rank_content`` is the participation ratio of the tokens
    after the per-position mean is subtracted -- the rank of the *content*, the part of
    the latent that differs between patients at the same place in the window. Like every
    participation ratio it is scale-free, so it says how many directions the content
    spans and nothing about how large the content is; read it together with
    ``position_share``, and trust it only while that share is well below 1.

    Computed in float64 on the CPU, like ``collapse_metrics``, from the last batch of
    the epoch. Returns ``(nan, nan)`` for fewer than two windows, where "between
    windows" has no meaning.
    """
    import torch

    z = torch.as_tensor(latents).detach()
    if z.ndim != 3:
        raise ValueError(f"content_collapse_metrics expects (B, P, E), got {tuple(z.shape)}")
    b, p, e = z.shape
    if b < 2:
        return float("nan"), float("nan")
    z = z.double().cpu()
    pos_mean = z.mean(dim=0, keepdim=True)                    # (1, P, E)
    content = (z - pos_mean).reshape(b * p, e)                # what differs between windows
    cov = (content.T @ content) / max(b * p - 1, 1)
    ev = torch.linalg.eigvalsh(cov).clamp_min(0)
    denom = (ev ** 2).sum()
    eff_rank_content = (ev.sum() ** 2 / denom).item() if denom > 0 else 0.0

    flat = z.reshape(b * p, e)
    total_var = flat.var(dim=0, unbiased=False).sum()
    between_pos = (pos_mean.squeeze(0) - flat.mean(dim=0, keepdim=True)).pow(2).mean(dim=0).sum()
    position_share = (between_pos / total_var).item() if total_var > 0 else float("nan")
    return eff_rank_content, position_share


def window_mean_share(latents) -> float:
    """Fraction of the total token variance carried by the per-window mean token.

    The per-window mean is the *persistent* component of a window's latents: the part that
    says which window (which patient, which glucose level and spread) the tokens came from
    rather than where in the window they sit. A SIGReg test taken per window over that
    window's own tokens (the ``temporal`` placement) asks each window's tokens to be
    standard normal *around zero*, which drives this component toward nothing; a July 2026
    analysis of LeWorldModel (arXiv 2607.26924) found exactly this bias toward suppressing
    the persistent component and centred the test on the residual instead. This number is
    how we see whether that is happening here. It is 0 when every window's tokens average
    to the same vector and 1 when the tokens do not vary within a window at all. Returns
    ``nan`` for fewer than two windows.
    """
    import torch

    z = torch.as_tensor(latents).detach()
    if z.ndim != 3:
        raise ValueError(f"window_mean_share expects (B, P, E), got {tuple(z.shape)}")
    b, p, e = z.shape
    if b < 2:
        return float("nan")
    z = z.double().cpu()
    flat = z.reshape(b * p, e)
    total_var = flat.var(dim=0, unbiased=False).sum()
    win_mean = z.mean(dim=1)                                   # (B, E)
    between_win = (win_mean - flat.mean(dim=0, keepdim=True)).pow(2).mean(dim=0).sum()
    return (between_win / total_var).item() if total_var > 0 else float("nan")


@dataclass
class WidestEncoder:
    """Which epoch's encoder to keep, when holdout loss and representation width disagree.

    Both CF-JEPA pretrainers select the checkpoint they call ``encoder_best.pt`` on the
    lowest holdout prediction loss, and nothing else. W21.8 measured that criterion
    disagreeing with representation health on the same run: effective rank rose to 91.96 of
    96 embedding dimensions by epoch 11, the lowest holdout loss arrived several epochs
    later at rank 83.36, and because only the best-loss and last-epoch encoders are written
    to disk, the epoch-11 encoder no longer exists. Every consumer of that pretrain --
    W21.7, W21.9, W21.18 and the two frozen pilots -- therefore reads an encoder eight and a
    half dimensions narrower than the one the run produced.

    The disagreement is not a coincidence, which is why the fix is a rule rather than a
    one-off. Falling prediction loss at falling rank is the direction of collapse: a
    predictor's job gets easier exactly as the representation it predicts loses directions,
    so loss alone prefers the narrower encoder, and in the limit it prefers the dead one.
    W21.5 is that limit -- rank 7.56 with a holdout loss a quarter of its healthy sibling's.

    Two things follow, and this class holds both. ``observe`` reports the epoch that widened
    the representation, so the caller can write a ``*_widest.pt`` companion and the peak is
    recoverable whatever the loss curve does afterwards. ``regressed`` reports that an epoch
    has given up more than ``tolerance`` of the widest rank seen, so the caller can decline
    to overwrite ``encoder_best.pt`` with it and say so in the log. A rank that was never
    measured is NaN and never blocks anything, matching ``CollapseStop``.

    ``tolerance`` of 0 accepts any rank, which is the behaviour of every pretrain before
    2026-09-19; the default 0.05 would have kept W21.8 at an encoder of rank 87.4 or wider.
    """

    tolerance: float = 0.05
    #: The widest effective rank seen so far, and the epoch that produced it. 0.0 until the
    #: first finite measurement, so the first measured epoch is always the widest.
    widest_rank: float = 0.0
    widest_epoch: int = 0

    def observe(self, eff_rank: float, epoch: int) -> bool:
        """Record ``eff_rank`` and answer whether it is the widest representation so far."""
        if eff_rank != eff_rank or eff_rank <= self.widest_rank:  # NaN is never the widest
            return False
        self.widest_rank, self.widest_epoch = eff_rank, epoch
        return True

    def regressed(self, eff_rank: float) -> bool:
        """Has ``eff_rank`` given up more than ``tolerance`` of the widest rank seen?"""
        if self.tolerance <= 0.0 or eff_rank != eff_rank or self.widest_rank <= 0.0:
            return False
        return eff_rank < self.widest_rank * (1.0 - self.tolerance)

    def threshold(self) -> float:
        return self.widest_rank * (1.0 - self.tolerance)

    def refusal(self, eff_rank: float, epoch: int, filename: str) -> str:
        return (
            f"  epoch {epoch} has the lowest holdout loss so far but its eff_rank "
            f"{eff_rank:.2f} is below {self.threshold():.2f}, the widest rank seen "
            f"({self.widest_rank:.2f} at epoch {self.widest_epoch}) less "
            f"{self.tolerance:.0%}. Falling loss at falling rank is the collapse direction, "
            f"so {filename} keeps the wider earlier encoder; the widest is saved separately."
        )
