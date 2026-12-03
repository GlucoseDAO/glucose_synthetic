"""A synthetic type 1 diabetes cohort from the simglucose UVA/Padova model.

Smoke test W41 pretrains on simulated people to see whether a mathematical model of glucose
metabolism teaches a forecaster anything. This module turns simglucose's 30 virtual patients into
many, lets each live a few days with meals, boluses and a pump, and writes the result as a
canonical cohort parquet (``CGM``, ``id``, ``date``, ``basal`` in U per 5 minutes, ``bolus``,
``carbs``, ``source_file``) that the unchanged trainer reads with ``--train``.

What is simulated, and what is not:

* The body is simglucose's ``T1DPatient``, called as released. Diversity comes from jittering the
  parameters that act only away from the fasting steady state (gut absorption, insulin action, the
  subcutaneous glucose lag), so the patient still rests at its published basal; and from a
  behaviour model, not from the body.
* Behaviour is where realism is tuned: meal times and sizes, how well carbohydrates are counted,
  missed and late boluses, correction boluses, rescue carbohydrates, a basal setting that does not
  quite match the body, and for most people an automated-delivery loop that raises, lowers and
  suspends basal from the sensor. Every knob is a field of :class:`Tuning`, so a realism pass edits
  a JSON file and nothing else.
* A longer stay can move a few of those rates, held for hours or days rather than redrawn every
  minute. The insulin-need factor, weekend meals, infusion-site absorption, illness, exercise, a
  28-day cycle and a shared seasonal climate are fields of :class:`Tuning` and are off unless a
  config sets them, so an older cohort is unchanged. The climate changes the rates of those terms
  across a calendar year. It does not add a sine to the glucose target. Stress, sensor warm-up and
  compression lows are still absent. Mixed-meal fat and protein are absent; :attr:`Tuning.gut_scale`
  slows the published carbohydrate appearance instead. The 2008 model also has constant endogenous
  glucose production; :attr:`Tuning.egp_circadian` puts a 24-hour sine on it, peaking at dawn.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

SOURCE_FILE = "SIM-simglucose"
STEP_MIN = 5
MINUTES_PER_DAY = 24 * 60
#: The sensor's reported range, as a Dexcom clips it.
CGM_MIN, CGM_MAX = 40.0, 400.0
#: A drifting loop target is not allowed to ask for more than this. The low side is
#: :attr:`Tuning.need_target_floor`.
TARGET_MAX = 180.0
#: Subcutaneous appearance (``ka1``, ``ka2``) is not allowed to jump by more than this.
SITE_FACTOR_MIN, SITE_FACTOR_MAX = 0.45, 2.2
#: Exercise activity codes. Rest leaves utilization alone; a bout suspends basal and raises
#: insulin-independent uptake; the hours after raise insulin-dependent uptake.
_REST, _BOUT, _AFTER = 0, 1, 2
#: Parameters of the virtual patient that vanish at the fasting steady state, so jittering them
#: keeps the published resting state and basal rate valid.
JITTER_KEYS = ("kabs", "kmax", "kmin", "Vmx", "p2u", "ki", "ksc")
#: Gut rates scaled together. The ratio kmax/kmin, which sets the shape of gastric emptying, stays put.
GUT_KEYS = ("kabs", "kmax", "kmin")


@dataclass
class Tuning:
    """Population knobs. Ranges are ``[low, high]`` and drawn uniformly per person."""

    patient_mix: dict[str, float] = field(default_factory=lambda: {"adult": 0.65, "adolescent": 0.2, "child": 0.15})
    jitter_sigma: float = 0.15
    loop_fraction: float = 0.6
    basal_factor: list[float] = field(default_factory=lambda: [0.75, 1.1])
    carb_count_sigma: list[float] = field(default_factory=lambda: [0.10, 0.45])
    miss_bolus_prob: list[float] = field(default_factory=lambda: [0.05, 0.30])
    bolus_delay_minutes: list[float] = field(default_factory=lambda: [-10.0, 20.0])
    meal_scale: list[float] = field(default_factory=lambda: [0.6, 1.0])
    meal_size_sigma: float = 0.25
    snack_prob: list[float] = field(default_factory=lambda: [0.2, 0.5])
    correction_threshold: list[float] = field(default_factory=lambda: [190.0, 300.0])
    loop_target: list[float] = field(default_factory=lambda: [105.0, 150.0])
    loop_max_basal_multiple: float = 3.0
    #: Share of meals a person writes down. Real people log some meals and not others, so the carbohydrate
    #: channel holds fewer grams than were eaten; the bolus is still dosed from the person's own count.
    log_prob: list[float] = field(default_factory=lambda: [0.45, 1.0])
    #: Fraction of the dose the carbohydrate ratio asks for that the person actually gives.
    dose_factor: list[float] = field(default_factory=lambda: [0.7, 1.05])
    #: Share of automated-delivery people whose loop also gives small automatic correction boluses, and the
    #: share of the correction each one covers.
    autobolus_fraction: float = 0.4
    autobolus_share: list[float] = field(default_factory=lambda: [0.15, 0.4])
    rescue_carb_grams: float = 15.0
    rescue_below: float = 65.0
    sensor: str = "Dexcom"
    #: Multiplies intestinal absorption and both gastric-emptying rates. 1 leaves the published
    #: UVA/Padova patient alone. Below 1 slows the whole appearance curve and is the stand-in for
    #: the fat and protein this model does not have: the same grams still appear, later, so the
    #: two-hour peak falls more than the daily mean.
    gut_scale: float = 1.0
    #: Fractional amplitude of a 24-hour sine on endogenous glucose production (``kp1``).
    #: 0 keeps the published constant production. The sine peaks at 06:00. The 2008 model has no
    #: dawn phenomenon, and without some production swing the day is too flat once meal peaks
    #: are brought down to the real two-hour rise.
    egp_circadian: float = 0.0
    #: Units of loop insulin above the scheduled basal gathered into one bolus. 0 leaves that
    #: insulin in the basal rate. The pump still delivers the same amount at the same minute, so
    #: glucose does not move; only the bolus count and the basal share do.
    microbolus_quantum: float = 0.0
    #: Share of the insulin above the scheduled basal that is gathered into those boluses.
    #: The rest stays in the basal rate. 1 moves all of the excess.
    microbolus_share: float = 1.0
    #: Share of automated-delivery people who gather that excess. The others keep it as basal,
    #: which is how the real bolus counts get a long upper tail without everyone having one.
    microbolus_fraction: float = 1.0
    dropouts_per_day: float = 0.3
    short_gap_share: float = 0.5
    long_gap_minutes: list[float] = field(default_factory=lambda: [30.0, 180.0])
    #: Stationary standard deviation, in mg/dL, of an AR(1) added to that day's loop target.
    #: 0 keeps the target at the person's drawn value. The same latent lowers scheduled basal;
    #: see :attr:`need_basal_log_sd`. Correlation from one day to the next is :attr:`need_ar`.
    need_target_sd: float = 0.0
    #: Stationary standard deviation of the log scheduled-basal multiplier that moves with the
    #: target offset. 0 leaves basal at the person's factor. The multiplier's long-run mean is 1.
    #: A higher target is paired with a lower basal, so the loop is not asked to cancel the schedule.
    need_basal_log_sd: float = 0.0
    #: Day-to-day correlation of the insulin-need latent. Values outside (-0.99, 0.99) are clipped.
    need_ar: float = 0.5
    #: Lowest glucose target a drifting day is allowed to ask for. The high side stops at
    #: ``TARGET_MAX``. A floor keeps a low draw from being chased into hypoglycemia.
    need_target_floor: float = 90.0
    #: Peak, in mg/dL, of a 28-day sine added to the target offset. 0 disables it. The phase is
    #: drawn once per person. The sine is part of the insulin-need factor, so basal moves with it.
    cycle_28_amplitude: float = 0.0
    #: Peak, in mg/dL, of a 365-day sine added to the same factor. 0 disables it. Leave it at 0
    #: for stays under a few months: over a short stay it is nearly a constant and widens the
    #: spread across people, which the behaviour grid already matches.
    season_amplitude: float = 0.0
    #: Meal-size multiplier on :attr:`weekend_days`, and how many hours dinner moves later on
    #: those days. 1 and 0 leave every day of the week the same. Weekday 0 is Monday.
    weekend_meal_scale: float = 1.0
    weekend_dinner_hours: float = 0.0
    weekend_days: list[int] = field(default_factory=lambda: [5, 6])
    #: Log standard deviation of a multiplier on subcutaneous insulin appearance (``ka1`` and
    #: ``ka2`` together). 0 disables it. A new draw is held for :attr:`site_days` days. The 2008
    #: parameter ``ki`` is the delay of insulin's effect on glucose production, not the site.
    site_ka_log_sd: float = 0.0
    site_days: list[float] = field(default_factory=lambda: [2.0, 4.0])
    #: Expected illness episodes per 30 days. 0 disables illness. An episode lasts
    #: :attr:`illness_days`, multiplies endogenous production by :attr:`illness_kp1`, multiplies
    #: insulin-dependent utilization ``Vmx`` by :attr:`illness_vmx`, and adds :attr:`illness_miss`
    #: to the probability of a missed bolus. :attr:`illness_target` is added to that day's
    #: loop target. A pure ``kp1`` or ``Vmx`` change is met with more basal, so the high
    #: would otherwise disappear; the target is the part the loop does not cancel.
    illness_per_30d: float = 0.0
    illness_days: list[float] = field(default_factory=lambda: [2.0, 4.0])
    illness_kp1: float = 1.12
    illness_vmx: float = 0.88
    illness_miss: float = 0.2
    illness_target: float = 0.0
    #: Expected exercise bouts per week, drawn once per person from this range. ``[0, 0]``
    #: disables exercise. A bout lasts :attr:`exercise_minutes` near the person's preferred hour,
    #: multiplies insulin-independent utilization ``Fsnc`` by ``1 + exercise_fsnc``, and suspends
    #: basal. For :attr:`exercise_after_hours` afterwards, ``Vmx`` is multiplied by :attr:`exercise_vmx`.
    exercise_per_week: list[float] = field(default_factory=lambda: [0.0, 0.0])
    exercise_minutes: list[float] = field(default_factory=lambda: [30.0, 90.0])
    exercise_hour: list[float] = field(default_factory=lambda: [7.0, 19.0])
    exercise_hour_sd: float = 1.2
    exercise_fsnc: float = 0.35
    exercise_vmx: float = 1.15
    exercise_after_hours: float = 3.0
    #: Seasonal amplitudes below are 0 unless a config sets them. Cold is
    #: ``cos(2π (day_of_year − 15) / 365)``: 1 in mid-January, −1 in mid-July, mean 0 over a year.
    #: A rate multiplier is ``1 + amplitude × cold`` and averages 1 over the year. The calendar is
    #: shared, so January is cold for every user. ``season_amplitude`` is the older target sine and
    #: stays 0: a month of it is a constant offset.
    #: Extra fraction of :attr:`illness_per_30d` at the cold peak. 0.5 makes mid-January 1.5 and
    #: mid-July 0.5. Episode length is unchanged.
    season_illness: float = 0.0
    #: Dinner grams and the evening-snack probability. Breakfast stays on the dawn clock.
    season_meal: float = 0.0
    #: Fractional winter rise in insulin-independent uptake ``Fsnc`` on minutes that are not an
    #: exercise bout. Summer is the same amount below 1.
    season_fsnc: float = 0.0
    #: Minutes the dawn peak and breakfast move later at the cold peak. July moves earlier by the
    #: same amount. 0 leaves the peak at 06:00.
    season_dawn_minutes: float = 0.0
    #: Fractional change in :attr:`egp_circadian` at the cold peak. The product with
    #: ``egp_circadian`` is kept below 1 so ``kp1`` cannot change sign.
    season_dawn_gain: float = 0.0
    #: How far the outdoor weekly exercise rate falls at the cold peak. Warm months rise by the
    #: same fraction. 0 leaves every week at the person's drawn rate.
    season_exercise: float = 0.0
    #: Minutes. At midsummer an outdoor bout starts this much earlier and lasts this much longer.
    #: Mid-January does the opposite.
    season_exercise_clock: float = 0.0
    #: Probability a person is outdoor. Indoor people keep the flat weekly rate. Drawn once, and
    #: only when :attr:`season_exercise` is positive, so a config with exercise and no season does
    #: not consume the draw.
    season_outdoor_fraction: float = 0.0
    #: When set, a warm week places one outdoor bout on a weekend day and the rest of that week's
    #: count on weekdays. A cold week keeps the whole count on weekdays. The expected count stays
    #: the seasonally modulated rate.
    season_weekend_bout: bool = False
    #: Cold slows subcutaneous appearance and heat speeds it: the day's ``ka1`` and ``ka2``
    #: multiplier averages ``1 − season_site × cold``. On a warm site the factor also fades across
    #: the wear and is recentered so the wear still averages that climate level.
    season_site: float = 0.0
    #: Fractional rise in the missed-bolus probability at the cold peak, on days that are not
    #: already illness. Illness still adds :attr:`illness_miss` on top of the unscaled probability.
    season_miss: float = 0.0
    #: Fractional rise in sensor dropouts at the warm peak. 0 keeps :attr:`dropouts_per_day` flat.
    season_dropout: float = 0.0

    @classmethod
    def from_json(cls, path: str | Path | None) -> "Tuning":
        if path is None:
            return cls()
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(raw) - known)
        if unknown:
            raise ValueError(f"unknown tuning keys {unknown}; known: {sorted(known)}")
        return cls(**raw)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def perturb_tuning(
    tuning: Tuning, rng: np.random.Generator, scale: float = 1.0,
) -> tuple[Tuning, list[str]]:
    """Move one to three S2008 population or behaviour knobs within safe bounds."""

    def shift(pair: list[float], delta: float, lo: float, hi: float) -> list[float]:
        low = float(min(max(pair[0] + delta * scale, lo), hi))
        high = float(min(max(pair[1] + delta * scale, low, lo), hi))
        return [low, high]

    def widen(pair: list[float], factor: float, lo: float, hi: float) -> list[float]:
        scaled = float(np.exp(np.log(factor) * scale))
        low = float(min(max(pair[0] * scaled, lo), hi))
        high = float(min(max(pair[1] * scaled, low, lo), hi))
        return [low, high]

    def clipped(value: float, delta: float, lo: float, hi: float) -> float:
        return float(np.clip(value + delta * scale, lo, hi))

    moves = {
        "loop_fraction": lambda: clipped(tuning.loop_fraction, float(rng.normal(0, 0.2)), 0.0, 1.0),
        "basal_factor": lambda: shift(tuning.basal_factor, float(rng.normal(0, 0.1)), 0.4, 1.5),
        "carb_count_sigma": lambda: widen(tuning.carb_count_sigma, float(np.exp(rng.normal(0, 0.4))), 0.02, 0.9),
        "miss_bolus_prob": lambda: widen(tuning.miss_bolus_prob, float(np.exp(rng.normal(0, 0.6))), 0.0, 0.7),
        "bolus_delay_minutes": lambda: shift(tuning.bolus_delay_minutes, float(rng.normal(0, 8.0)), -30.0, 60.0),
        "meal_scale": lambda: widen(tuning.meal_scale, float(np.exp(rng.normal(0, 0.25))), 0.25, 2.0),
        "correction_threshold": lambda: shift(tuning.correction_threshold, float(rng.normal(0, 25.0)), 140.0, 380.0),
        "loop_target": lambda: shift(tuning.loop_target, float(rng.normal(0, 12.0)), 90.0, 190.0),
        "loop_max_basal_multiple": lambda: clipped(tuning.loop_max_basal_multiple, float(rng.normal(0, 0.6)), 1.5, 5.0),
        "jitter_sigma": lambda: clipped(tuning.jitter_sigma, float(rng.normal(0, 0.05)), 0.0, 0.4),
        "log_prob": lambda: shift(tuning.log_prob, float(rng.normal(0, 0.12)), 0.1, 1.0),
        "dose_factor": lambda: shift(tuning.dose_factor, float(rng.normal(0, 0.1)), 0.3, 1.3),
        "autobolus_fraction": lambda: clipped(tuning.autobolus_fraction, float(rng.normal(0, 0.2)), 0.0, 1.0),
        "autobolus_share": lambda: widen(tuning.autobolus_share, float(np.exp(rng.normal(0, 0.4))), 0.05, 0.8),
        "snack_prob": lambda: shift(tuning.snack_prob, float(rng.normal(0, 0.12)), 0.0, 1.0),
        "meal_size_sigma": lambda: clipped(tuning.meal_size_sigma, float(rng.normal(0, 0.08)), 0.05, 0.6),
        "gut_scale": lambda: float(np.clip(tuning.gut_scale * float(np.exp(rng.normal(0, 0.15) * scale)), 0.25, 1.5)),
        "egp_circadian": lambda: clipped(tuning.egp_circadian, float(rng.normal(0, 0.1)), 0.0, 0.8),
        "microbolus_quantum": lambda: clipped(tuning.microbolus_quantum, float(rng.normal(0, 0.4)), 0.0, 3.0),
        "microbolus_share": lambda: clipped(tuning.microbolus_share, float(rng.normal(0, 0.15)), 0.0, 1.0),
        "microbolus_fraction": lambda: clipped(tuning.microbolus_fraction, float(rng.normal(0, 0.15)), 0.0, 1.0),
    }
    chosen = [str(name) for name in rng.choice(list(moves), size=int(rng.integers(1, 4)), replace=False)]
    return replace(tuning, **{name: moves[name]() for name in chosen}), chosen


def _uniform(rng: np.random.Generator, pair: list[float]) -> float:
    return float(rng.uniform(pair[0], pair[1]))


def jitter_params(params: pd.Series, rng: np.random.Generator, sigma: float) -> pd.Series:
    """A copy of a virtual patient whose dynamics-only parameters are scaled by a common factor.

    ``kmax`` and ``kmin`` move together so the gut's fast rate stays above its slow one.
    """
    out = params.copy()
    common = float(np.clip(np.exp(rng.normal(0.0, sigma)), 0.6, 1.6))
    out["kmax"] *= common
    out["kmin"] *= common
    for key in ("kabs", "Vmx", "p2u", "ki", "ksc"):
        out[key] *= float(np.clip(np.exp(rng.normal(0.0, sigma)), 0.6, 1.6))
    return out


def split_excess_basal(
    rate_u_min: float, scheduled_u_min: float, bucket_u: float, quantum_u: float, share: float = 1.0
) -> tuple[float, float, float]:
    """Record a share of the insulin above the scheduled basal as boluses of ``quantum_u`` units.

    Returns ``(basal rate to record, bolus units emitted this minute, bucket still held)``.
    Emitted units plus the change in the bucket equal ``share`` of the excess, and the recorded
    basal rate carries the rest, so the total insulin is the rate that was infused. ``quantum_u``
    or ``share`` of 0 records the rate unchanged.
    """
    if quantum_u <= 0.0 or share <= 0.0 or rate_u_min <= scheduled_u_min:
        return rate_u_min, 0.0, bucket_u
    excess = (rate_u_min - scheduled_u_min) * share
    bucket_u += excess
    emit = 0.0
    if bucket_u >= quantum_u:
        n_quanta = int(bucket_u / quantum_u)
        emit = n_quanta * quantum_u
        bucket_u -= emit
    return rate_u_min - excess, emit, bucket_u


def circadian_egp_factor(minute: int, amplitude: float, phase_minutes: float = 0.0) -> float:
    """Multiplier on ``kp1`` at ``minute``. Peaks at 06:00, troughs at 18:00, and is 1 at amplitude 0.

    ``phase_minutes`` moves the peak later. 60 puts it at 07:00. Negative values move it earlier.
    """
    if amplitude == 0.0:
        return 1.0
    shifted = (float(minute % 1440) - phase_minutes) % 1440.0
    return 1.0 + amplitude * float(np.sin(2.0 * np.pi * shifted / 1440.0))


def day_numbers(start: datetime, days: int) -> np.ndarray:
    """Day of year for each day of a stay, 1 on 1 January. Leap days keep their calendar number."""
    first = np.datetime64(start.date(), "D")
    dates = first + np.arange(days, dtype=np.int64)
    january = dates.astype("datetime64[Y]").astype("datetime64[D]")
    return (dates - january).astype(np.int64) + 1


def cold_from_doy(doy: np.ndarray | float) -> np.ndarray:
    """1 in mid-January, −1 in mid-July, mean 0 across day-of-year 1 through 365."""
    values = np.asarray(doy, dtype=float)
    return np.cos(2.0 * np.pi * (values - 15.0) / 365.0)


def cold_series(start: datetime, days: int) -> np.ndarray:
    """Cold for each day of a stay that begins on ``start``. Shared by every user."""
    return np.asarray(cold_from_doy(day_numbers(start, days)), dtype=float)


def climate_on(tuning: Tuning) -> bool:
    """True when any seasonal amplitude would change a stay."""
    return (
        tuning.season_illness != 0.0
        or tuning.season_meal != 0.0
        or tuning.season_fsnc != 0.0
        or tuning.season_dawn_minutes != 0.0
        or tuning.season_dawn_gain != 0.0
        or tuning.season_exercise != 0.0
        or tuning.season_site != 0.0
        or tuning.season_miss != 0.0
        or tuning.season_dropout != 0.0
    )


def scale_gut(params: pd.Series, scale: float) -> pd.Series:
    """A copy whose absorption and gastric-emptying rates are multiplied by ``scale``.

    ``kmax`` and ``kmin`` move by the same factor, so the fast and slow phases of emptying keep
    their published ratio and the meal simply takes longer to appear. ``kmax`` is kept strictly
    above ``kmin``; the patient's ODE uses that order when it blends the two rates.
    """
    if scale <= 0.0:
        raise ValueError(f"gut_scale must be positive, got {scale}")
    out = params.copy()
    for key in GUT_KEYS:
        out[key] = float(out[key]) * scale
    if float(out["kmax"]) <= float(out["kmin"]):
        out["kmax"] = float(out["kmin"]) * 1.05
    return out


@dataclass
class Person:
    """One simulated person's fixed behaviour."""

    base_name: str
    loop: bool
    basal_factor: float
    carb_count_sigma: float
    miss_bolus_prob: float
    bolus_delay: float
    meal_scale: float
    snack_prob: float
    correction_threshold: float
    target: float
    log_prob: float = 1.0
    dose_factor: float = 1.0
    autobolus_share: float = 0.0


def sample_person(rng: np.random.Generator, tuning: Tuning, base_names: dict[str, list[str]]) -> Person:
    kinds = list(tuning.patient_mix)
    weights = np.array([tuning.patient_mix[k] for k in kinds], dtype=float)
    kind = kinds[int(rng.choice(len(kinds), p=weights / weights.sum()))]
    loop = bool(rng.random() < tuning.loop_fraction)
    # Drawn in a fixed order so a cohort built from an older tuning file keeps its people.
    return Person(
        base_name=str(rng.choice(base_names[kind])),
        loop=loop,
        basal_factor=_uniform(rng, tuning.basal_factor),
        carb_count_sigma=_uniform(rng, tuning.carb_count_sigma),
        miss_bolus_prob=_uniform(rng, tuning.miss_bolus_prob),
        bolus_delay=_uniform(rng, tuning.bolus_delay_minutes),
        meal_scale=_uniform(rng, tuning.meal_scale),
        snack_prob=_uniform(rng, tuning.snack_prob),
        correction_threshold=_uniform(rng, tuning.correction_threshold),
        target=_uniform(rng, tuning.loop_target),
        log_prob=_uniform(rng, tuning.log_prob),
        dose_factor=_uniform(rng, tuning.dose_factor),
        autobolus_share=(_uniform(rng, tuning.autobolus_share) if loop and rng.random() < tuning.autobolus_fraction else 0.0),
    )


@dataclass
class Stay:
    """Multipliers for one stay. Off terms are zeros, ones, or ``None``, and they draw no random numbers."""

    target_offset: np.ndarray
    basal_multiplier: np.ndarray
    site_ka: np.ndarray
    illness: np.ndarray
    activity: np.ndarray | None
    #: Cold index, one per day. Zeros when the climate is off, so it draws no dates and no random numbers.
    cold: np.ndarray
    #: True when this person's exercise follows the weather. False for indoor people and whenever
    #: :attr:`Tuning.season_exercise` is 0.
    outdoor: bool = False


def insulin_need_series(rng: np.random.Generator, days: int, tuning: Tuning) -> tuple[np.ndarray, np.ndarray]:
    """Per-day target offset in mg/dL, and a scheduled-basal multiplier whose long-run mean is 1.

    The latent is an AR(1) with correlation :attr:`Tuning.need_ar` and stationary variance 1.
    The 28-day and seasonal sines are added to that latent before it becomes a target offset.
    Basal moves in the opposite direction, by ``need_basal_log_sd`` at one standard deviation of
    the target term, so a day with a higher target is given a lower schedule. Draws nothing when
    every amplitude is 0.
    """
    offsets = np.zeros(days)
    mult = np.ones(days)
    ar_on = tuning.need_target_sd > 0.0 or tuning.need_basal_log_sd > 0.0
    cycle_on = tuning.cycle_28_amplitude > 0.0
    season_on = tuning.season_amplitude > 0.0
    if not ar_on and not cycle_on and not season_on:
        return offsets, mult
    z = np.zeros(days)
    if ar_on:
        rho = float(np.clip(tuning.need_ar, -0.99, 0.99))
        eps = rng.normal(0.0, 1.0, size=days)
        innov = float(np.sqrt(1.0 - rho * rho))
        z[0] = float(eps[0])
        for day in range(1, days):
            z[day] = rho * z[day - 1] + innov * float(eps[day])
    phase_28 = float(rng.uniform(0.0, 2.0 * np.pi)) if cycle_on else 0.0
    phase_year = float(rng.uniform(0.0, 2.0 * np.pi)) if season_on else 0.0
    t = np.arange(days, dtype=float)
    offsets = tuning.need_target_sd * z
    if cycle_on:
        offsets = offsets + tuning.cycle_28_amplitude * np.sin(2.0 * np.pi * t / 28.0 + phase_28)
    if season_on:
        offsets = offsets + tuning.season_amplitude * np.sin(2.0 * np.pi * t / 365.0 + phase_year)
    if tuning.need_basal_log_sd > 0.0 and tuning.need_target_sd > 0.0:
        scale = tuning.need_basal_log_sd / tuning.need_target_sd
        log_m = -scale * offsets
        var_off = (
            tuning.need_target_sd ** 2
            + 0.5 * tuning.cycle_28_amplitude ** 2
            + 0.5 * tuning.season_amplitude ** 2
        )
        var_log = scale ** 2 * var_off
    elif tuning.need_basal_log_sd > 0.0:
        log_m = -tuning.need_basal_log_sd * z
        var_log = tuning.need_basal_log_sd ** 2
    else:
        return offsets, mult
    return offsets, np.exp(log_m - 0.5 * var_log)


def site_factors(rng: np.random.Generator, days: int, tuning: Tuning) -> np.ndarray:
    """Per-day multiplier on ``ka1`` and ``ka2``. Held for a block of days. Geometric mean 1."""
    factors = np.ones(days)
    if tuning.site_ka_log_sd <= 0.0:
        return factors
    low = int(tuning.site_days[0])
    high = int(tuning.site_days[1])
    if high < low:
        high = low
    sigma = tuning.site_ka_log_sd
    day = 0
    while day < days:
        span = int(rng.integers(low, high + 1))
        draw = float(np.exp(rng.normal(-0.5 * sigma * sigma, sigma)))
        factors[day : day + span] = float(np.clip(draw, SITE_FACTOR_MIN, SITE_FACTOR_MAX))
        day += span
    return factors


def _illness_bounds(tuning: Tuning) -> tuple[int, int]:
    low = int(tuning.illness_days[0])
    high = int(tuning.illness_days[1])
    if high < low:
        high = low
    return low, high


def illness_mask(
    rng: np.random.Generator, days: int, tuning: Tuning, cold: np.ndarray | None = None,
) -> np.ndarray:
    """Per-day illness. Episodes last ``illness_days``.

    With :attr:`Tuning.season_illness` at 0 the count is one Poisson draw and the starts are
    uniform, which is the draw an older config uses. A positive amplitude makes the daily hazard
    ``illness_per_30d / 30 × (1 + season_illness × cold)`` so cold months carry more episodes.
    """
    mask = np.zeros(days, dtype=bool)
    if tuning.illness_per_30d <= 0.0 or days <= 0:
        return mask
    low, high = _illness_bounds(tuning)
    if tuning.season_illness != 0.0 and cold is not None:
        hazard = tuning.illness_per_30d / 30.0 * np.maximum(0.0, 1.0 + tuning.season_illness * cold)
        for day in range(days):
            n_here = int(rng.poisson(float(hazard[day])))
            for _ in range(n_here):
                span = int(rng.integers(low, high + 1))
                mask[day : day + span] = True
        return mask
    n_episodes = int(rng.poisson(tuning.illness_per_30d * days / 30.0))
    for _ in range(n_episodes):
        start = int(rng.integers(0, days))
        span = int(rng.integers(low, high + 1))
        mask[start : start + span] = True
    return mask


def _paint_bout(activity: np.ndarray, start: int, dur: int, after: int) -> None:
    total = len(activity)
    if start >= total or dur <= 0:
        return
    end = min(start + dur, total)
    if after > 0:
        activity[end : min(end + after, total)] = _AFTER
    activity[start:end] = _BOUT


def _stamp_bout(
    activity: np.ndarray, rng: np.random.Generator, tuning: Tuning, day: int, preferred: float,
    hour_shift: float, duration_shift: float,
) -> None:
    hour = float(np.clip(rng.normal(preferred + hour_shift, tuning.exercise_hour_sd), 5.0, 21.0))
    raw = float(rng.uniform(tuning.exercise_minutes[0], tuning.exercise_minutes[1])) + duration_shift
    dur = int(round(float(np.clip(raw, 15.0, 180.0))))
    start = day * MINUTES_PER_DAY + int(round(hour * 60.0))
    _paint_bout(activity, start, dur, int(round(tuning.exercise_after_hours * 60.0)))


def _flat_exercise(
    rng: np.random.Generator, total_minutes: int, tuning: Tuning, days: int, rate: float, preferred: float,
) -> np.ndarray:
    """The unseasoned placement: bouts on any day, at the person's preferred hour.

    The draws match the exercise loop from before the climate existed: one Poisson count, then a
    day, an hour and a duration per bout, with no extra clip on the duration.
    """
    n_bouts = int(rng.poisson(rate * days / 7.0))
    activity = np.zeros(total_minutes, dtype=np.int8)
    after = int(round(tuning.exercise_after_hours * 60.0))
    for _ in range(n_bouts):
        day = int(rng.integers(0, days))
        hour = float(np.clip(rng.normal(preferred, tuning.exercise_hour_sd), 5.0, 21.0))
        dur = int(round(float(rng.uniform(tuning.exercise_minutes[0], tuning.exercise_minutes[1]))))
        start = day * MINUTES_PER_DAY + int(round(hour * 60.0))
        _paint_bout(activity, start, dur, after)
    return activity


def _seasonal_exercise(
    rng: np.random.Generator, total_minutes: int, tuning: Tuning, days: int, cold: np.ndarray, start_weekday: int,
) -> tuple[np.ndarray, bool]:
    """Outdoor people follow the weather. Indoor people keep the flat weekly rate."""
    outdoor = bool(rng.random() < tuning.season_outdoor_fraction)
    rate = float(rng.uniform(tuning.exercise_per_week[0], tuning.exercise_per_week[1]))
    preferred = float(rng.uniform(tuning.exercise_hour[0], tuning.exercise_hour[1]))
    if not outdoor:
        return _flat_exercise(rng, total_minutes, tuning, days, rate, preferred), False
    activity = np.zeros(total_minutes, dtype=np.int8)
    weekend = {int(day) for day in tuning.weekend_days}
    day = 0
    while day < days:
        week_end = min(day + 7, days)
        cold_week = float(np.mean(cold[day:week_end]))
        factor = max(0.0, 1.0 - tuning.season_exercise * cold_week)
        n_bouts = int(rng.poisson(rate * factor * (week_end - day) / 7.0))
        weekdays: list[int] = []
        weekends: list[int] = []
        for cursor in range(day, week_end):
            if ((start_weekday + cursor) % 7) in weekend:
                weekends.append(cursor)
            else:
                weekdays.append(cursor)
        chosen: list[int] = []
        place_on_weekend = bool(tuning.season_weekend_bout) and cold_week < 0.0 and bool(weekends)
        if place_on_weekend and n_bouts > 0:
            chosen.append(int(rng.choice(np.asarray(weekends, dtype=int))))
            rest = n_bouts - 1
            pool = weekdays or weekends
            if rest > 0:
                picked = rng.choice(np.asarray(pool, dtype=int), size=rest, replace=True)
                chosen.extend(int(item) for item in np.atleast_1d(picked))
        elif n_bouts > 0:
            pool = weekdays if tuning.season_weekend_bout and cold_week >= 0.0 and weekdays else weekdays + weekends
            picked = rng.choice(np.asarray(pool, dtype=int), size=n_bouts, replace=True)
            chosen.extend(int(item) for item in np.atleast_1d(picked))
        for chosen_day in chosen:
            day_cold = float(cold[chosen_day])
            hour_shift = tuning.season_exercise_clock * day_cold / 60.0
            duration_shift = -tuning.season_exercise_clock * day_cold
            _stamp_bout(activity, rng, tuning, chosen_day, preferred, hour_shift, duration_shift)
        day = week_end
    return activity, True


def draw_exercise(
    rng: np.random.Generator,
    total_minutes: int,
    tuning: Tuning,
    cold: np.ndarray | None = None,
    start_weekday: int = 0,
) -> tuple[np.ndarray | None, bool]:
    """Per-minute activity, and whether this person is outdoor.

    ``season_exercise`` at 0 uses one Poisson count for the whole stay and draws nothing about
    the weather, so an older exercise config keeps its bouts.
    """
    low, high = tuning.exercise_per_week
    if high <= 0.0 and low <= 0.0:
        return None, False
    if total_minutes <= 0:
        return np.zeros(0, dtype=np.int8), False
    days = max(total_minutes // MINUTES_PER_DAY, 1)
    if tuning.season_exercise > 0.0 and cold is not None and len(cold) >= days:
        return _seasonal_exercise(rng, total_minutes, tuning, days, cold, start_weekday)
    rate = float(rng.uniform(low, high))
    preferred = float(rng.uniform(tuning.exercise_hour[0], tuning.exercise_hour[1]))
    return _flat_exercise(rng, total_minutes, tuning, days, rate, preferred), False


def exercise_activity(
    rng: np.random.Generator,
    total_minutes: int,
    tuning: Tuning,
    cold: np.ndarray | None = None,
    start_weekday: int = 0,
) -> np.ndarray | None:
    """Per-minute activity code, or ``None`` when the weekly rate is zero.

    The preferred hour is drawn once for the person. Each bout is a Poisson event around that hour.
    """
    activity, _outdoor = draw_exercise(rng, total_minutes, tuning, cold, start_weekday)
    return activity


def apply_site_climate(factors: np.ndarray, cold: np.ndarray, tuning: Tuning) -> np.ndarray:
    """Scale a site series by the cold index, and fade warm wears.

    The geometric draws are unchanged when :attr:`Tuning.season_site` is 0. A warm block decays
    from slightly high to slightly low and is rescaled so its mean stays the climate level.
    """
    if tuning.season_site == 0.0 or len(factors) == 0:
        return factors
    climate = 1.0 - tuning.season_site * cold[: len(factors)]
    out = factors * climate
    day = 0
    while day < len(factors):
        end = day + 1
        while end < len(factors) and factors[end] == factors[day]:
            end += 1
        if float(np.mean(cold[day:end])) < 0.0 and 2 <= end - day <= 14:
            ramp = np.linspace(1.0 + tuning.season_site, 1.0 - tuning.season_site, end - day)
            decayed = out[day:end] * ramp
            target = float(np.mean(out[day:end]))
            mean_decay = float(np.mean(decayed))
            if mean_decay > 0.0 and target > 0.0:
                decayed = decayed * (target / mean_decay)
            out[day:end] = decayed
        day = end
    return np.clip(out, SITE_FACTOR_MIN, SITE_FACTOR_MAX)


def _bout_counts(activity: np.ndarray | None, days: int) -> np.ndarray:
    counts = np.zeros(days, dtype=np.int16)
    if activity is None or len(activity) == 0:
        return counts
    on = activity == _BOUT
    starts = np.zeros(len(on), dtype=bool)
    starts[0] = bool(on[0])
    if len(on) > 1:
        starts[1:] = on[1:] & ~on[:-1]
    day_index = np.flatnonzero(starts) // MINUTES_PER_DAY
    if len(day_index) == 0:
        return counts
    counted = np.bincount(day_index, minlength=days)
    counts[:days] = counted[:days]
    return counts


def build_stay(
    rng: np.random.Generator, days: int, tuning: Tuning, start: datetime | None = None, start_weekday: int = 0,
) -> Stay:
    """The long-stay multipliers, drawn in a fixed order before the meals.

    With every amplitude at its default this consumes no random numbers, so the meal sequence
    of an older tuning is unchanged. The climate uses ``start`` as a calendar date and draws no
    extra numbers of its own beyond the terms it retimes.
    """
    if start is not None:
        start_weekday = start.weekday()
    dated = cold_series(start, days) if start is not None and climate_on(tuning) else None
    cold = dated if dated is not None else np.zeros(days)
    offsets, basal = insulin_need_series(rng, days, tuning)
    site = apply_site_climate(site_factors(rng, days, tuning), cold, tuning)
    illness = illness_mask(rng, days, tuning, dated if tuning.season_illness != 0.0 else None)
    activity, outdoor = draw_exercise(
        rng, days * MINUTES_PER_DAY, tuning, dated if tuning.season_exercise != 0.0 else None, start_weekday,
    )
    return Stay(
        target_offset=offsets,
        basal_multiplier=basal,
        site_ka=site,
        illness=illness,
        activity=activity,
        cold=cold,
        outdoor=outdoor,
    )


#: (probability, mean hour, sd hours, mean grams, snack, dinner). Snack probabilities are
#: replaced by the person's own. Dinner is the meal the weekend delay moves.
_MEALS = (
    (0.90, 7.5, 1.0, 45.0, False, False),
    (0.0, 10.5, 0.7, 18.0, True, False),
    (0.90, 12.5, 1.0, 70.0, False, False),
    (0.0, 15.5, 0.8, 18.0, True, False),
    (0.95, 18.5, 1.2, 80.0, False, True),
    (0.0, 21.5, 0.8, 15.0, True, False),
)


def meal_plan(
    rng: np.random.Generator,
    person: Person,
    tuning: Tuning,
    days: int,
    start_weekday: int = 0,
    start: datetime | None = None,
) -> dict[int, float]:
    """``{minute since start: true grams}`` for every meal of the stay.

    ``start_weekday`` is the weekday of day 0, Monday being 0. It changes a meal only when the
    weekend scale or the dinner delay is set. ``start``, when given, is the calendar date of day 0
    and overrides that weekday. Dinner and the evening snack carry :attr:`Tuning.season_meal`.
    Breakfast moves with :attr:`Tuning.season_dawn_minutes`. Both are no-ops at amplitude 0, and
    they consume no random numbers of their own.
    """
    if start is not None:
        start_weekday = start.weekday()
    plan: dict[int, float] = {}
    weekend = {int(day) for day in tuning.weekend_days}
    delay = tuning.weekend_dinner_hours
    weekend_scale = tuning.weekend_meal_scale
    use_climate = start is not None and (tuning.season_meal != 0.0 or tuning.season_dawn_minutes != 0.0)
    cold = cold_series(start, days) if use_climate and start is not None else None
    for day in range(days):
        on_weekend = ((start_weekday + day) % 7) in weekend
        day_cold = float(cold[day]) if cold is not None else 0.0
        for prob, hour, sd, grams, snack, dinner in _MEALS:
            chance = person.snack_prob if snack else prob
            if cold is not None and snack and hour >= 20.0 and tuning.season_meal != 0.0:
                chance = float(np.clip(chance * (1.0 + tuning.season_meal * day_cold), 0.0, 0.95))
            if rng.random() >= chance:
                continue
            clock = float(np.clip(rng.normal(hour, sd), hour - 2.5 * sd, hour + 2.5 * sd))
            if on_weekend and dinner and delay != 0.0:
                clock += delay
            if cold is not None and not snack and not dinner and hour < 12.0 and tuning.season_dawn_minutes != 0.0:
                clock += tuning.season_dawn_minutes * day_cold / 60.0
            minute = int(round((day * 24 + clock) * 60))
            amount = grams * person.meal_scale * float(np.exp(rng.normal(0.0, tuning.meal_size_sigma)))
            if on_weekend and weekend_scale != 1.0:
                amount *= weekend_scale
            if cold is not None and dinner and tuning.season_meal != 0.0:
                amount *= 1.0 + tuning.season_meal * day_cold
            plan[minute] = plan.get(minute, 0.0) + max(round(amount), 5)
    return plan


def _read_simglucose_csv(name: str) -> pd.DataFrame:
    """Read a parameter table shipped inside the simglucose package.

    Importing the package pulls in Gym, which still warns that ``pkg_resources`` is deprecated.
    """
    import warnings
    from importlib.resources import as_file, files

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="pkg_resources is deprecated", category=UserWarning)
        resource = files("simglucose").joinpath("params", name)
        with as_file(resource) as path:
            return pd.read_csv(path)


def _simglucose() -> tuple[Any, Any, Any]:
    """Patient and sensor classes. Gym still imports ``pkg_resources``; that warning is not ours."""
    import warnings

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="pkg_resources is deprecated", category=UserWarning)
        from simglucose.patient.t1dpatient import Action, T1DPatient
        from simglucose.sensor.cgm import CGMSensor
    return Action, T1DPatient, CGMSensor


def _load_quest() -> pd.DataFrame:
    return _read_simglucose_csv("Quest.csv")


def _load_patients() -> pd.DataFrame:
    return _read_simglucose_csv("vpatient_params.csv")


_PATIENTS: pd.DataFrame | None = None
_QUESTS: pd.DataFrame | None = None
_BASE_NAMES: dict[str, list[str]] | None = None


def _tables() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[str]]]:
    """Patient and quest tables, read once per process.

    A pool worker imports this module on its own, so the cache is per worker rather than shared.
    """
    global _PATIENTS, _QUESTS, _BASE_NAMES
    if _PATIENTS is None or _QUESTS is None or _BASE_NAMES is None:
        patients = _load_patients().set_index("Name", drop=False)
        names = patients["Name"].astype(str).tolist()
        _PATIENTS = patients
        _QUESTS = _load_quest().set_index("Name", drop=False)
        _BASE_NAMES = {
            kind: [name for name in names if name.startswith(kind)]
            for kind in ("adult", "adolescent", "child")
        }
    return _PATIENTS, _QUESTS, _BASE_NAMES


def _preload_tables() -> None:
    """Pool initializer. The parameter files are in memory before the first person runs."""
    _tables()


def base_patient_names() -> dict[str, list[str]]:
    return _tables()[2]


def simulate_person(
    params: pd.Series,
    quest: pd.Series,
    person: Person,
    tuning: Tuning,
    days: int,
    seed: int,
    start_weekday: int = 0,
    start: datetime | None = None,
) -> dict[str, np.ndarray]:
    """Run one person for ``days`` days and return the 5-minute series.

    Keys: ``cgm`` (mg/dL, sensor), ``basal_uh`` (U/h delivered, averaged over the step),
    ``bolus_u`` and ``carbs_g`` (what the person logged, not what they ate). Also ``illness_day``
    and ``bout_day``, one count per day, and ``outdoor`` (a bool stored as 0 or 1).

    ``start_weekday`` is the weekday of minute 0, Monday being 0. ``start`` is the calendar date
    of that minute; the climate reads it and, when it is set, it replaces ``start_weekday``.
    The long-stay terms are drawn before the meals and do nothing when their amplitudes are 0.
    """
    Action, T1DPatient, CGMSensor = _simglucose()

    if start is not None:
        start_weekday = start.weekday()
    rng = np.random.default_rng(seed)
    held = build_stay(rng, days, tuning, start=start, start_weekday=start_weekday)
    patient = T1DPatient(params, seed=seed)
    sensor = CGMSensor.withName(tuning.sensor, seed=seed)
    sched_u_min = float(params.u2ss * params.BW / 6000.0) * person.basal_factor
    cr, cf = float(quest.CR), float(quest.CF)
    kp1_base = float(params.kp1)
    vmx_base = float(params.Vmx)
    fsnc_base = float(params.Fsnc)
    ka1_base = float(params.ka1)
    ka2_base = float(params.ka2)
    total = days * MINUTES_PER_DAY
    meals = meal_plan(rng, person, tuning, days, start_weekday, start=start)
    illness_on = tuning.illness_per_30d > 0.0
    site_on = tuning.site_ka_log_sd > 0.0 or tuning.season_site != 0.0
    need_on = (
        tuning.need_target_sd > 0.0
        or tuning.need_basal_log_sd > 0.0
        or tuning.cycle_28_amplitude > 0.0
        or tuning.season_amplitude > 0.0
    )
    move_production = tuning.egp_circadian != 0.0 or illness_on
    move_vmx = illness_on or held.activity is not None

    boluses: dict[int, float] = {}
    logged: dict[int, float] = {}
    for minute, grams in meals.items():
        counted = max(grams * float(np.exp(rng.normal(0.0, person.carb_count_sigma))), 0.0)
        if rng.random() < person.log_prob:
            logged[minute] = logged.get(minute, 0.0) + round(counted)
        miss_p = person.miss_bolus_prob
        meal_day = minute // MINUTES_PER_DAY
        if illness_on and 0 <= meal_day < days and bool(held.illness[meal_day]):
            miss_p = min(0.95, miss_p + tuning.illness_miss)
        elif tuning.season_miss != 0.0 and 0 <= meal_day < days:
            miss_p = float(np.clip(
                miss_p * (1.0 + tuning.season_miss * float(held.cold[meal_day])), 0.0, 0.95,
            ))
        if rng.random() >= miss_p:
            at = minute + int(round(person.bolus_delay))
            boluses[at] = boluses.get(at, 0.0) + person.dose_factor * counted / cr

    n = total // STEP_MIN
    cgm_out = np.full(n, np.nan)
    basal_out = np.zeros(n)
    bolus_out = np.zeros(n)
    carbs_out = np.zeros(n)
    cgm = float(patient.observation.Gsub)
    history: list[float] = [cgm]
    rate_u_min = sched_u_min
    last_correction = -10_000
    last_rescue = -10_000
    last_auto = -10_000
    pending_bolus: dict[int, float] = dict(boluses)
    micro_bucket = 0.0
    # A generator of its own, so choosing who gathers microboluses does not move the meal draws.
    uses_micro = (
        person.loop
        and tuning.microbolus_quantum > 0.0
        and tuning.microbolus_share > 0.0
        and (tuning.microbolus_fraction >= 1.0 or np.random.default_rng([seed, 17]).random() < tuning.microbolus_fraction)
    )
    for minute in range(total):
        step = minute // STEP_MIN
        day = minute // MINUTES_PER_DAY
        if need_on or (illness_on and tuning.illness_target != 0.0 and bool(held.illness[day])):
            offset = float(held.target_offset[day]) if need_on else 0.0
            if illness_on and bool(held.illness[day]):
                offset += tuning.illness_target
            target = float(np.clip(person.target + offset, tuning.need_target_floor, TARGET_MAX))
            sched = sched_u_min * (float(held.basal_multiplier[day]) if need_on else 1.0)
        else:
            target = person.target
            sched = sched_u_min
        if minute % STEP_MIN == 0:
            cgm = float(np.clip(sensor.measure(patient), CGM_MIN, CGM_MAX))
            history.append(cgm)
            if len(history) > 4:
                del history[0]
            if person.loop:
                slope = (history[-1] - history[-4]) / 15.0 if len(history) >= 4 else 0.0
                eventual = cgm + 30.0 * slope
                if min(cgm, eventual) < 75.0:
                    rate_u_min = 0.0
                else:
                    extra_u = (eventual - target) / cf
                    rate_u_min = float(np.clip(sched + extra_u / 30.0, 0.0,
                                               sched * tuning.loop_max_basal_multiple))
            else:
                rate_u_min = sched
            if (cgm > person.correction_threshold and minute - last_correction > 180
                    and rng.random() < 0.5):
                correction = max(0.0, person.dose_factor * (cgm - target) / cf)
                pending_bolus[minute] = pending_bolus.get(minute, 0.0) + correction
                last_correction = minute
            if person.autobolus_share > 0.0 and len(history) >= 4:
                slope = (history[-1] - history[-4]) / 15.0
                eventual = cgm + 30.0 * slope
                if slope > 0.3 and eventual > 170.0 and minute - last_auto >= 15:
                    # Floored at 0: with a target above 170 (illness_target raises it) a prediction between 170
                    # and the target gave a negative bolus, which drove the subcutaneous insulin below zero, where
                    # simglucose freezes it, so no insulin reached the body again and glucose climbed without bound.
                    auto = max(0.0, min(person.autobolus_share * (eventual - target) / cf, 0.6))
                    pending_bolus[minute] = pending_bolus.get(minute, 0.0) + auto
                    last_auto = minute
            if cgm < tuning.rescue_below and minute - last_rescue > 45:
                meals[minute] = meals.get(minute, 0.0) + tuning.rescue_carb_grams
                if rng.random() < 0.5:
                    logged[minute] = logged.get(minute, 0.0) + tuning.rescue_carb_grams
                last_rescue = minute
            cgm_out[step] = cgm
        else:
            sensor.measure(patient)
        bolus = pending_bolus.pop(minute, 0.0)
        eat = meals.get(minute, 0.0)
        if move_production:
            ill_scale = tuning.illness_kp1 if illness_on and bool(held.illness[day]) else 1.0
            amplitude = tuning.egp_circadian
            phase = 0.0
            if tuning.season_dawn_gain != 0.0 or tuning.season_dawn_minutes != 0.0:
                day_cold = float(held.cold[day])
                amplitude = tuning.egp_circadian * (1.0 + tuning.season_dawn_gain * day_cold)
                if amplitude >= 1.0:
                    amplitude = 0.999
                phase = tuning.season_dawn_minutes * day_cold
            patient._params.kp1 = kp1_base * circadian_egp_factor(minute, amplitude, phase) * ill_scale
        if move_vmx:
            vmx_scale = tuning.illness_vmx if illness_on and bool(held.illness[day]) else 1.0
            if held.activity is not None and int(held.activity[minute]) == _AFTER:
                vmx_scale *= tuning.exercise_vmx
            patient._params.Vmx = vmx_base * vmx_scale
        delivered = rate_u_min
        bout = held.activity is not None and int(held.activity[minute]) == _BOUT
        if bout:
            patient._params.Fsnc = fsnc_base * (1.0 + tuning.exercise_fsnc)
            delivered = 0.0
        elif tuning.season_fsnc != 0.0:
            patient._params.Fsnc = fsnc_base * (1.0 + tuning.season_fsnc * float(held.cold[day]))
        elif held.activity is not None:
            patient._params.Fsnc = fsnc_base
        if site_on:
            factor = float(held.site_ka[day])
            patient._params.ka1 = ka1_base * factor
            patient._params.ka2 = ka2_base * factor
        recorded_rate, micro, micro_bucket = split_excess_basal(
            delivered,
            sched if uses_micro else delivered,
            micro_bucket,
            tuning.microbolus_quantum if uses_micro else 0.0,
            tuning.microbolus_share,
        )
        patient.step(Action(CHO=eat, insulin=delivered + bolus))
        basal_out[step] += recorded_rate * 60.0 / STEP_MIN
        bolus_out[step] += bolus + micro
        carbs_out[step] += logged.get(minute, 0.0)
    if micro_bucket > 0.0:
        bolus_out[-1] += micro_bucket
    return {
        "cgm": cgm_out,
        "basal_uh": basal_out,
        "bolus_u": bolus_out,
        "carbs_g": carbs_out,
        "illness_day": held.illness.astype(np.uint8),
        "bout_day": _bout_counts(held.activity, days),
        "outdoor": np.array(1 if held.outdoor else 0, dtype=np.uint8),
    }


_OUTPUT_COLUMNS = (
    "CGM", "id", "date", "basal", "bolus", "carbs", "source_file", "is_test", "insulin", "heartrate", "steps",
)


def _apply_dropouts(
    columns: dict[str, np.ndarray], rng: np.random.Generator, tuning: Tuning, cold: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Blank the sensor for a few minutes, or remove whole rows for a longer stretch.

    A short gap (10 or 15 minutes) leaves the rows and empties the reading, which the trainer's
    forward fill bridges. A long one deletes the rows, which the adapter reads as a break between
    two series, as it does a real sensor that was off. The short blank includes its last index,
    matching ``DataFrame.loc``, which is closed on the right.

    ``season_dropout`` raises the daily rate in warm weather. At 0 the count is one Poisson draw
    for the whole stay, which is the draw an older config uses.
    """
    n = len(columns["cgm"])
    keep = np.ones(n, dtype=bool)
    cgm = columns["cgm"].copy()
    steps_per_day = MINUTES_PER_DAY // STEP_MIN

    def _one_gap(start: int) -> None:
        if rng.random() < tuning.short_gap_share:
            end = start + int(rng.integers(2, 4))
            cgm[start:end + 1] = np.nan
        else:
            length = int(np.exp(rng.uniform(
                np.log(tuning.long_gap_minutes[0]), np.log(tuning.long_gap_minutes[1]),
            )) // STEP_MIN)
            keep[start:start + max(length, 4)] = False

    if tuning.season_dropout != 0.0 and cold is not None and len(cold) > 0:
        n_days = int(np.ceil(n / steps_per_day))
        for day in range(min(n_days, len(cold))):
            rate = tuning.dropouts_per_day * max(0.0, 1.0 - tuning.season_dropout * float(cold[day]))
            day_start = day * steps_per_day
            day_end = min(day_start + steps_per_day, n)
            if day_end <= day_start:
                continue
            for _ in range(int(rng.poisson(rate))):
                _one_gap(int(rng.integers(day_start, day_end)))
    else:
        days = n * STEP_MIN / 1440.0
        for _ in range(int(rng.poisson(tuning.dropouts_per_day * days))):
            _one_gap(int(rng.integers(0, n)))
    kept = {name: values[keep] for name, values in columns.items()}
    kept["cgm"] = cgm[keep]
    return kept


def _cohort_frame(columns: dict[str, np.ndarray], index: int) -> pl.DataFrame:
    """One person's canonical rows. Basal is U per 5 minutes."""
    n = len(columns["cgm"])
    return pl.DataFrame({
        "CGM": columns["cgm"],
        "date": columns["date"],
        "basal": columns["basal"],
        "bolus": columns["bolus"],
        "carbs": columns["carbs"],
        "insulin": np.full(n, np.nan),
        "heartrate": np.full(n, np.nan),
        "steps": np.full(n, np.nan),
    }).with_columns(
        pl.lit(f"sim{index:05d}").alias("id"),
        pl.lit(SOURCE_FILE).alias("source_file"),
        pl.lit(False).alias("is_test"),
        pl.col("CGM", "basal", "bolus", "carbs", "insulin", "heartrate", "steps").cast(pl.Float64),
        pl.col("date").cast(pl.Datetime("ns")),
    ).select(_OUTPUT_COLUMNS)


def _simulate_task(args: tuple) -> tuple[pl.DataFrame, dict[str, Any]]:
    if len(args) == 6:
        index, seed, days, tuning_dict, start_iso, start_jitter_days = args
    else:
        index, seed, days, tuning_dict, start_iso = args
        start_jitter_days = 365
    tuning = Tuning(**tuning_dict)
    rng = np.random.default_rng([seed, index])
    patients, quests, names = _tables()
    person = sample_person(rng, tuning, names)
    params = scale_gut(jitter_params(patients.loc[person.base_name], rng, tuning.jitter_sigma), tuning.gut_scale)
    sim_seed = int(rng.integers(1, 2**31 - 1))
    offset = int(rng.integers(0, start_jitter_days)) if start_jitter_days > 0 else 0
    start = datetime.fromisoformat(start_iso) + timedelta(days=offset)
    raw = simulate_person(
        params, quests.loc[person.base_name], person, tuning, days, sim_seed, start.weekday(), start=start,
    )
    n = len(raw["cgm"])
    dates = np.datetime64(start, "ns") + np.arange(n, dtype=np.int64) * np.timedelta64(STEP_MIN, "m")
    cold = cold_series(start, days) if tuning.season_dropout != 0.0 else None
    columns = _apply_dropouts({
        "cgm": raw["cgm"],
        "date": dates,
        "basal": raw["basal_uh"] / 12.0,
        "bolus": raw["bolus_u"],
        "carbs": raw["carbs_g"],
    }, rng, tuning, cold)
    record = asdict(person)
    record["start"] = start.date().isoformat()
    record["outdoor"] = bool(int(raw["outdoor"]))
    record["illness_day"] = raw["illness_day"].astype(int).tolist()
    record["bout_day"] = raw["bout_day"].astype(int).tolist()
    return _cohort_frame(columns, index), record


def _map_tasks(tasks: list[tuple], workers: int, pool: Any) -> list[tuple[pl.DataFrame, dict[str, Any]]]:
    if pool is not None:
        return pool.map(_simulate_task, tasks, chunksize=1)
    if workers > 1:
        from multiprocessing import Pool

        with Pool(workers, initializer=_preload_tables) as owned:
            return owned.map(_simulate_task, tasks, chunksize=1)
    _preload_tables()
    return [_simulate_task(task) for task in tasks]


def simulate_cohort(
    *,
    n_people: int,
    days: int,
    seed: int,
    workers: int,
    tuning: Tuning,
    start: str = "2024-01-01T00:00:00",
    pool: Any = None,
    start_jitter_days: int = 365,
) -> tuple[pl.DataFrame, list[dict[str, Any]]]:
    """Simulate ``n_people`` and return one Polars table plus the per-person behaviour records.

    Pass ``pool`` to reuse workers across calls. The caller owns that pool and its initializer
    should be :func:`_preload_tables`. ``start_jitter_days`` is 365 so each person still begins on
    a random day of the year. ``0`` pins every person to ``start``, which is what a shared-calendar
    probe uses. The random draw is skipped only in that pinned case.
    """
    tasks = [(i, seed, days, tuning.to_json(), start, start_jitter_days) for i in range(n_people)]
    results = _map_tasks(tasks, workers, pool)
    frame = pl.concat([row[0] for row in results], how="vertical")
    people = [{"id": f"sim{i:05d}", **row[1]} for i, row in enumerate(results)]
    return frame, people


def generate(out: Path, *, n_people: int, days: int, seed: int, workers: int, tuning: Tuning,
             start: str = "2024-01-01T00:00:00") -> dict[str, Any]:
    """Simulate ``n_people`` and write the parquet and a ``.meta.json`` beside it."""
    import warnings

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="pkg_resources is deprecated", category=UserWarning)
        import simglucose as sg  # fail here, before any work, if it is missing

    began = time.time()
    table, people = simulate_cohort(
        n_people=n_people, days=days, seed=seed, workers=workers, tuning=tuning, start=start,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    table.write_parquet(out)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()

    meta = {
        "generator": "uva-padova-s2008",
        "source_file": SOURCE_FILE,
        "n_people": n_people, "days": days, "seed": seed, "rows": table.height,
        "simglucose_version": getattr(sg, "__version__", "unknown"),
        "tuning": tuning.to_json(), "people": people,
        "parquet_sha256": digest, "seconds": round(time.time() - began, 1),
        "basal_unit": "U per 5 minutes (canonical reader converts to U/hour)",
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta
