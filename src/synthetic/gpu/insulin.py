"""Rapid-acting insulin types for the UVA/Padova body: absorption rates and an absorption delay per type.

The original model gives every person one subcutaneous insulin, their template's kd, ka1 and ka2, with no delay
before the first compartment, so plasma insulin starts rising at minute 0. Measured lispro and aspart take 25 to 29
minutes to reach half their peak. ``docs/synthetic/INSULIN_AND_RESCUE_EVIDENCE.md`` collects the measurements and
``scripts/evidence/insulin_type_fit.py`` and ``insulin_pump_fit.py`` fit the rows below to them (our own fits, to a
mean subject with a one-compartment plasma, not peer-reviewed).

A person of a type keeps the spread of their own template: their kd and ka2 are multiplied by the type's ratio to the
standard row, and ka1 and the delay tau are set by type. By pump, Fiasp's early speed-up is larger than by
injection and ultra-rapid lispro's about half (``PUMP``); regular human insulin and the standard analogues are the
same either way. Measured results of the change are in ``docs/synthetic/ADDITIONS.md``.
"""
from __future__ import annotations

import numpy as np

from synthetic.gpu import patient as U

STANDARD, FIASP, LYUMJEV, REGULAR = "standard", "fiasp", "lyumjev", "regular"
TYPES = (STANDARD, FIASP, LYUMJEV, REGULAR)
# kd, ka1, ka2 per minute, tau in minutes; injection rows from insulin_type_fit.py.
INJECTION = {
    STANDARD: (0.0217, 0.00001, 0.0193, 4.5),
    FIASP: (0.0133, 0.00257, 0.0311, 3.6),
    LYUMJEV: (0.0772, 0.00092, 0.0156, 0.0),
    REGULAR: (0.0145, 0.00012, 0.0147, 9.4),
}
# Pump rows from insulin_pump_fit.py: Fiasp's advantage over aspart is larger by pump, ultra-rapid lispro's half.
PUMP = {
    **INJECTION,
    FIASP: (0.0125, 0.00098, 0.0656, 0.0),
    LYUMJEV: (0.0314, 0.00065, 0.0171, 1.9),
}
_KD, _KA1, _KA2 = (U.PARAMS.index(n) for n in ("kd", "ka1", "ka2"))


def draw_type(rng: np.random.Generator, fiasp: float, lyumjev: float, regular: float) -> str:
    """One person's rapid-acting insulin, from the shares of their delivery mode; the rest are standard."""
    u = rng.random()
    for kind, share in ((FIASP, fiasp), (LYUMJEV, lyumjev), (REGULAR, regular)):
        if u < share:
            return kind
        u -= share
    return STANDARD


def apply_type(params: np.ndarray, kind: str, pump: bool) -> tuple[np.ndarray, float]:
    """A copy of a body's parameter vector with insulin ``kind``'s absorption, and its delay in minutes."""
    kd, ka1, ka2, tau = (PUMP if pump else INJECTION)[kind]
    std = INJECTION[STANDARD]
    out = np.array(params, dtype=float, copy=True)
    out[_KD] *= kd / std[0]
    out[_KA2] *= ka2 / std[2]
    out[_KA1] = ka1
    return out, float(tau)
