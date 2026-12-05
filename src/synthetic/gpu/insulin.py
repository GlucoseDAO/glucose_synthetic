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


# Insulin action: how strongly and how fast a unit acts once it is in plasma (docs/synthetic/ADDITIONS.md, section 5).
_VMX, _KP1, _KP3, _IB, _P2U, _KI = (U.PARAMS.index(n) for n in ("Vmx", "kp1", "kp3", "Ib", "p2u", "ki"))


def draw_action(rng: np.random.Generator, sensitivity: tuple, speed: tuple) -> tuple[float, float]:
    """One person's insulin-action multipliers, each log-normal around its median: ``(median, log_sd)``."""
    s = float(sensitivity[0] * np.exp(rng.normal(0.0, sensitivity[1])))
    r = float(speed[0] * np.exp(rng.normal(0.0, speed[1])))
    return s, r


def apply_action(params: np.ndarray, sensitivity: float, speed: float) -> np.ndarray:
    """A copy of a body with insulin action scaled.

    ``sensitivity`` multiplies Vmx (insulin-dependent glucose utilisation) and kp3 (insulin's suppression of the
    liver's glucose output); kp1 grows by (sensitivity - 1) * kp3 * Ib, so the basal steady state, where the delayed
    insulin equals the basal Ib, is unchanged. ``speed`` multiplies p2u (the rate of remote insulin action on
    utilisation) and ki (the delay of insulin's action on the liver)."""
    out = np.array(params, dtype=float, copy=True)
    out[_KP1] += (sensitivity - 1.0) * out[_KP3] * out[_IB]
    out[_KP3] *= sensitivity
    out[_VMX] *= sensitivity
    out[_P2U] *= speed
    out[_KI] *= speed
    return out
