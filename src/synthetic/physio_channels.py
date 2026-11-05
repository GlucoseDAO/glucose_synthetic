"""Past-only channels from Tidepool's insulin and carbohydrate response curves.

Smoke test W41 asks whether a mathematical model of glucose metabolism, handed to a forecaster
as extra input channels, helps at all. The curves are the ones in Tidepool's
``tidepool_data_science_models`` (``PalermInsulinModel`` and ``CesconCarbModel``), written here
as 5-minute kernels so a whole series is filtered in one pass instead of simulated event by
event. ``tests/test_physio_channels.py`` pins the kernels to the formulas in that package.

**Every channel at step t depends on events at steps at or before t and on nothing after it.**
That is what makes the channels past-only: they are a deterministic function of the treatment
history the forecaster is already given. :func:`projection_channels` is the one exception in
spirit, not in fact: it reports where the model says glucose will move over the next 30 to 120
minutes because of doses and meals already logged. It is still computed from the past alone, but
a forecaster that reads it receives the model's own forecast, so a CITRAS arm that declares "no
future covariates" must not be given it as a future-aligned stream. The feature smoke test uses it
only to measure the upper end of what the model could add.

Population constants stand in for each person's insulin sensitivity (ISF, mg/dL per unit) and
carb ratio (CIR, grams per unit). Per-person settings estimated from a whole record would carry
information from the person's later days into earlier windows.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STEP_MIN = 5
#: Tidepool runs its curves for 8 hours; a dose older than that is treated as spent.
KERNEL_STEPS = 96
STEPS_PER_HOUR = 12
#: Raw MetaboNet and the canonical frame both carry basal as a rate; one 5-minute step delivers
#: rate / 12 units.
BASAL_PULSE_DIVISOR = float(STEPS_PER_HOUR)
#: How far back the basal reference looks: 24 hours of 5-minute steps.
BASAL_REFERENCE_STEPS = 288

CHANNEL_NAMES: tuple[str, ...] = ("iob", "cob", "insulin_rate", "carb_rate")

#: Cescon absorption time (minutes) to its decay constant tau (minutes), the rows of Tidepool's
#: ``absorption_time_hrs_tau_map`` the smoke test uses.
CARB_TAU_BY_ABSORPTION: dict[int, int] = {120: 21, 180: 34, 240: 47, 300: 60}


@dataclass(frozen=True)
class PhysioParams:
    """The population constants every person is given."""

    isf: float = 50.0
    cir: float = 12.0
    tau1: float = 55.0
    tau2: float = 70.0
    carb_absorb_minutes: int = 180
    carb_theta: float = 20.0


def insulin_kernels(p: PhysioParams, steps: int = KERNEL_STEPS) -> tuple[np.ndarray, np.ndarray]:
    """``(iob, cumulative_effect)`` per unit of insulin, at 5-minute lags 0 to ``steps - 1``.

    The curve is Palerm's second-order response, evaluated at 1-minute resolution and cleared by
    a cumulative sum exactly as ``PalermInsulinModel.run`` does, then sampled every 5 minutes.
    ``cumulative_effect`` is the glucose change in mg/dL (negative for insulin).
    """
    t = np.arange(steps * STEP_MIN, dtype=float)
    curve = (np.exp(-t / p.tau2) - np.exp(-t / p.tau1)) / (p.tau2 - p.tau1)
    cleared = np.cumsum(curve)
    iob = 1.0 - cleared
    effect = -p.isf * cleared
    return iob[::STEP_MIN], effect[::STEP_MIN]


def carb_kernels(p: PhysioParams, steps: int = KERNEL_STEPS) -> tuple[np.ndarray, np.ndarray]:
    """``(cob, cumulative_effect)`` per gram of carbohydrate, at 5-minute lags 0 to ``steps - 1``.

    Cescon's curve: nothing is absorbed for ``theta`` minutes, then the absorbed fraction rises as
    ``1 - exp((theta - t) / tau)``. ``cumulative_effect`` is mg/dL per gram, ``isf / cir`` at the
    end of absorption.
    """
    tau = CARB_TAU_BY_ABSORPTION[int(p.carb_absorb_minutes)]
    t = np.arange(steps, dtype=float) * STEP_MIN
    absorbed = (1.0 - np.exp((p.carb_theta - t) / tau)) * (t >= p.carb_theta)
    return 1.0 - absorbed, (p.isf / p.cir) * absorbed


def _fir(x: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """``out[t] = sum_j x[t - j] * kernel[j]``: each step sees itself and earlier steps only."""
    return np.convolve(x, kernel)[: len(x)]


def _clean(a: np.ndarray) -> np.ndarray:
    return np.nan_to_num(np.asarray(a, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)


def _trailing_mean(x: np.ndarray, window: int) -> np.ndarray:
    """Mean of the last ``window`` values up to and including each step (fewer at the start)."""
    c = np.concatenate([[0.0], np.cumsum(x)])
    idx = np.arange(1, len(x) + 1)
    lo = np.maximum(idx - window, 0)
    return (c[idx] - c[lo]) / (idx - lo)


def _insulin_events(basal_uh: np.ndarray, bolus_u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(all_insulin, deviation)`` per step, in units.

    ``all_insulin`` is the bolus plus the basal pulse and drives insulin on board. ``deviation``
    is the bolus plus the basal pulse minus its own trailing 24-hour mean, which is what moves
    glucose away from the level the usual basal holds it at: a steady basal is not a push on
    glucose, a suspension or a surge is.
    """
    pulse = _clean(basal_uh) / BASAL_PULSE_DIVISOR
    bolus = _clean(bolus_u)
    return bolus + pulse, bolus + (pulse - _trailing_mean(pulse, BASAL_REFERENCE_STEPS))


def physio_channels(
    basal_uh: np.ndarray, bolus_u: np.ndarray, carbs_g: np.ndarray, params: PhysioParams | None = None
) -> dict[str, np.ndarray]:
    """The four model channels for one series on a 5-minute grid.

    Inputs are equal-length arrays: basal in U/h, bolus in U, carbohydrates in g. Missing values
    count as nothing logged. The outputs are float32 arrays of the same length:

    * ``iob``: insulin on board in units, from the bolus and the basal pulses;
    * ``cob``: carbohydrates still to be absorbed, in grams;
    * ``insulin_rate``: the glucose change per step the model credits to insulin, mg/dL, from the
      bolus and the basal's departure from its own recent level;
    * ``carb_rate``: the glucose change per step the model credits to meals, mg/dL.

    The first 8 hours of a series under-count, because doses before it began are unknown.
    """
    p = params or PhysioParams()
    iob_k, ins_cum = insulin_kernels(p)
    cob_k, carb_cum = carb_kernels(p)
    all_insulin, deviation = _insulin_events(basal_uh, bolus_u)
    carbs = _clean(carbs_g)
    out = {
        "iob": _fir(all_insulin, iob_k),
        "cob": _fir(carbs, cob_k),
        "insulin_rate": _fir(deviation, np.diff(ins_cum, prepend=0.0)),
        "carb_rate": _fir(carbs, np.diff(carb_cum, prepend=0.0)),
    }
    return {k: v.astype(np.float32) for k, v in out.items()}


def projection_channels(
    basal_uh: np.ndarray,
    bolus_u: np.ndarray,
    carbs_g: np.ndarray,
    params: PhysioParams | None = None,
    horizons: tuple[int, ...] = (6, 12, 18, 24),
) -> dict[str, np.ndarray]:
    """How far the model says glucose will move over the next ``h`` steps from logged events.

    For each horizon ``h`` (in 5-minute steps) the value at step t is the change in the summed
    model effect between t and t + h, counting only events at or before t. Names are
    ``proj_insulin_h<h>`` and ``proj_carbs_h<h>``, in mg/dL. See the module note on why a
    "no future covariates" arm must not be given these as a stream over the forecast steps.
    """
    p = params or PhysioParams()
    longest = max(horizons)
    _, ins_cum = insulin_kernels(p, KERNEL_STEPS + longest)
    _, carb_cum = carb_kernels(p, KERNEL_STEPS + longest)
    _, deviation = _insulin_events(basal_uh, bolus_u)
    carbs = _clean(carbs_g)
    out: dict[str, np.ndarray] = {}
    for h in horizons:
        out[f"proj_insulin_h{h}"] = _fir(deviation, ins_cum[h:h + KERNEL_STEPS] - ins_cum[:KERNEL_STEPS])
        out[f"proj_carbs_h{h}"] = _fir(carbs, carb_cum[h:h + KERNEL_STEPS] - carb_cum[:KERNEL_STEPS])
    return {k: v.astype(np.float32) for k, v in out.items()}
