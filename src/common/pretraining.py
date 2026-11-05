#!/usr/bin/env python3
"""What a run's pretrained weights were trained on, and whether that touches the board.

METHODOLOGY §3 requires checking a pretrained CGM checkpoint's corpus against
MetaboNet's cohorts before using it. This module is where that check lives, so the
answer is attached to the *submitted run* rather than guessed from the template.

**Why it is three-valued.** "Not known to overlap" is not "known not to overlap".
`citras-fm` publishes no corpus, so its exposure is UNKNOWN -- and reporting UNKNOWN
as clean is the failure this module exists to prevent (AGENTS.md, *Coding standards*:
an answer is true / false / unknown and `None` is never `False`).
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import StrEnum

#: MetaboNet's 14 live cohorts, as they appear in ``source_file``.
METABONET_COHORTS: frozenset[str] = frozenset({
    "AZT1D", "BrisT1D", "CTR3", "DCLP3", "DCLP5", "Flair", "HUPA-UCM",
    "IOBP2", "Loop", "OhioT1DM", "PEDAP", "ReplaceBG", "ShanghaiT1DM", "T1D-UOM",
})


class Exposure(StrEnum):
    """Whether a run's pretrained weights have seen MetaboNet cohorts."""

    NONE = "none"          # no pretrained weights at all
    DISJOINT = "disjoint"  # corpus known, and it contains no MetaboNet cohort
    OVERLAP = "overlap"    # corpus known, and it contains at least one
    UNKNOWN = "unknown"    # weights loaded, corpus not documented


#: Artifact token -> the cohorts its pretraining corpus contains. A token matches if
#: it appears in any provenance field of the run's metadata. ``None`` means the
#: publisher documents no corpus, which is UNKNOWN and never DISJOINT.
PRETRAINING_CORPORA: dict[str, frozenset[str] | None] = {
    # fixtures/jepa_zoo/encoders/jepa-288/config.json records
    # csv=data/input/loop_and_ai_ready/loop_ai_ready_joined2.csv
    "jepa-288": frozenset({"Loop"}),
    "sugar_one_1.0": frozenset({"Loop"}),
    # hitachi-nlp/citras-fm publishes no pretraining corpus in its model card.
    "citras-fm": None,
    # opencgm Lane A: stanford, shanghai_t2dm, big_ideas, colas -- none MetaboNet.
    "lane-a": frozenset(),
}

#: Metadata keys that may name a pretrained artifact.
PROVENANCE_KEYS: tuple[str, ...] = (
    "jepa_init", "encoder_init", "trunk_init", "citras_base_model",
    "init_from", "pretrained_from", "base_model",
)


def _provenance_values(meta: Mapping[str, object]) -> list[str]:
    return [str(meta[k]) for k in PROVENANCE_KEYS if str(meta.get(k) or "").strip()]


def classify_exposure(
    meta: Mapping[str, object], cohorts_scored: Sequence[str]
) -> tuple[Exposure, frozenset[str]]:
    """Exposure of this run's pretrained weights to the cohorts being scored.

    Returns the verdict and the overlapping cohorts (empty unless ``OVERLAP``).
    """
    values = _provenance_values(meta)
    if not values:
        return Exposure.NONE, frozenset()
    scored = {c for c in cohorts_scored if c in METABONET_COHORTS}
    seen: set[str] = set()
    documented = False
    for value in values:
        for token, corpus in PRETRAINING_CORPORA.items():
            if token.lower() in value.lower():
                if corpus is None:
                    return Exposure.UNKNOWN, frozenset()
                documented = True
                seen |= set(corpus)
    if not documented:
        return Exposure.UNKNOWN, frozenset()
    overlap = frozenset(seen & scored)
    return (Exposure.OVERLAP, overlap) if overlap else (Exposure.DISJOINT, frozenset())


def exposure_warning(
    meta: Mapping[str, object], cohorts_scored: Sequence[str]
) -> str | None:
    """One line for the submit log, or ``None`` when there is nothing to say."""
    verdict, overlap = classify_exposure(meta, cohorts_scored)
    if verdict is Exposure.NONE or verdict is Exposure.DISJOINT:
        return None
    if verdict is Exposure.UNKNOWN:
        return (
            "Provenance: this run loads pretrained weights whose training corpus is not "
            "documented. Exposure to the scored cohorts is UNKNOWN -- not cleared. "
            "See METHODOLOGY §3."
        )
    names = ", ".join(sorted(overlap))
    return (
        f"Warning: this run's pretrained weights were trained on {names}, which "
        f"{'is' if len(overlap) == 1 else 'are'} in the scored set. Live scores on "
        f"{names} are optimistic (training overlap). See METHODOLOGY §3."
    )
