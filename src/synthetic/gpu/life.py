#!/usr/bin/env python3
"""Imperfect people with logical reactions, three ways of delivering insulin, on the GPU.

``synthetic.gpu.generator_behaviour`` reproduces the generator's own behaviour exactly, and ``synthetic.gpu.parity`` checks it against
the generator's CPU loop. This module keeps that plan (the body, the meals, the planned meal boluses, the drifts and
the sensor noise) and replaces the minute loop's behaviour, following Anton Kulaga (2026-12-02):

- "we have to add self injection people to simulator. Also usually self injecting people make mistakes so some
  injections are done just to fix";
- "same for loopers do not expect them to be perfect";
- "make behavior logical, people get low or high from time to time and try to correct by food or injection. Just
  make sure that nobody goes to 30 or 400".

**Delivery.** Each person is a closed-loop user, an open-loop pump user (a fixed basal schedule, boluses by hand)
or a person who injects (multiple daily injections, MDI). The generator's own loop draw decides who loops, so the
people stay who they were; among the others a share inject (:class:`Life`).

**Injecting people.** A long-acting dose once a day (for some, split in two), at the person's usual time, sometimes
late or forgotten, mis-titrated by a per-person factor and absorbed with day-to-day variation; it enters the body as
a slow, nearly flat 24-hour insulin profile (ramp over 3 h, flat to 18 h, tapering to 26 h), which cannot be
suspended for exercise or a low. Meal shots are rounded to the pen's step, given before, at or after the meal, and
missed more often than on a pump.

**Everyone.** Meal boluses are sometimes late. A person looks at the sensor a few times a day (more often on a pump,
whose alarms prompt them); above their correction threshold they correct, and how much of the insulin still acting
they subtract is a per-person trait, so some stack. Reactions grow with distance: above 250 a check corrects with
high probability, above 300 always and again after an hour if glucose is not falling, and a pump user then also
changes the infusion set, which ends a failed site; above 350 the person no longer subtracts the insulin still acting,
and even asleep half of them wake within each five minutes.
Below 70 the person eats 15 to 40 g, sometimes more than needed, and again after 15 minutes if still low; below 55
everyone acts at once. Pump and loop users have failed infusion sites (insulin absorbed at a fraction until the set
is changed); loop users have spells with the loop off (sensor warm-up every 10 days, other breaks), when the pump
falls back to its schedule.

**Sleep** (Anton Kulaga, 2026-12-02: "they usually do not eat during sleep and can get up low or high as you notice mistakes
later than during day"). Each person sleeps at their own time (bed 21:30 to 01:00, 6.5 to 8.5 h, the same clock
moved a little each night). Asleep, nobody looks at the sensor, eats or corrects; only an alarm wakes them, a low
below 55 with a per-person chance (lower on injections) and a high above 300 with a smaller one. Whatever went
wrong overnight is therefore found and fixed on waking.

**Settings fitted to the body where they are used.** The generator doses with the template patient's carb ratio
and correction factor, while each simulated body is that template jittered by up to 35 %, so a correction or a meal
dose could be several times what the body takes (an adult went from 300 to 34 mg/dL on one correction). The model's
glucose uptake grows with glucose, so a unit lowers a high far more than a normal reading: a factor measured at rest
gave a 27 U correction at 330, and the clinical 1800 / TDD rule was too weak to hold a 132 g meal. :func:`titrate`
therefore measures each body on the GPU in the range where people correct: a meal of 1.5 g/kg raises glucose, and the
same meal with 1 U beside it gives the correction factor (the difference four to six hours on); the meal against an
untouched twin gives the carb ratio. Each person uses those times a per-person error (``settings_log_sd``), and
their planned meal boluses are rescaled from the template's ratio to theirs.

**Portions.** Meal sizes, and the doses and logs that go with them, scale with body weight to the power 0.75
relative to a 70 kg adult (``portion_ref_kg``), since the generator gives every body the same portions.

**Bound.** A person whose noise-free glucose leaves 40 to 400 mg/dL is flagged (``out_of_bounds``); the caller
rejects and redraws them and reports how many.

**Insulin types and rescue carbohydrates** (``docs/synthetic/ADDITIONS.md``), both off unless the settings switch them
on. With ``insulin_types`` each person gets a rapid-acting insulin, drawn per delivery mode from the shares MetaboNet
records (standard lispro or aspart, Fiasp, ultra-rapid lispro, regular human), and :mod:`synthetic.gpu.insulin` turns
it into their own absorption rates and an absorption delay. With ``rescue_gut`` the carbohydrates eaten for a low go
through a fast gut of their own (:mod:`synthetic.gpu.patient`), not the meal's.

Random numbers for everything here come from streams of their own (``[sim_seed, 41]`` and on), so the generator's
draws, and with them the people, the meals and the sensor noise, are those of ``generator_behaviour.plan``.
"""
from __future__ import annotations

import math
import os
import sys
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from synthetic.gpu import generator_behaviour as BT
from synthetic.gpu import insulin as IN
from synthetic.gpu import meals as ME
from synthetic.gpu import patient as U
from synthetic.generators import uva_padova as up

STEP, DAY = BT.STEP, BT.DAY
LOOP, PUMP, MDI = 0, 1, 2
MODE_NAMES = {LOOP: "loop", PUMP: "pump", MDI: "mdi"}
# SIMULATION_CONFIG names another file of the same shape, for a candidate setting.
CONFIG = Path(os.environ.get("SIMULATION_CONFIG") or Path(__file__).resolve().parent / "simulation.yaml")


def load_config(path: Path | None = None) -> dict:
    """The simulation's settings: ``generator`` (the generator's Tuning) and ``behaviour`` (``Life``)."""
    import yaml
    return yaml.safe_load(Path(path or CONFIG).read_text())


@dataclass
class Life:
    """Settings of the imperfect behaviour, read from ``simulation.yaml`` beside this module (``Life.load()``).

    The YAML file is the one source of the values and of their comments; ranges are drawn uniformly per person.
    """

    mdi_share_of_open: float
    la_time_hour: tuple
    la_split_share: float
    la_titration_log_sd: float
    la_absorption_log_sd: float
    la_forget: tuple
    la_late: tuple
    pen_step: tuple
    mdi_extra_miss: tuple
    mdi_timing: tuple
    late_bolus_share: tuple
    checks_per_day: dict
    stack: dict
    correction_gap_min: dict
    prebed_hours: float
    prebed_factor: float
    p_correct_above_250: float
    low_notice: tuple
    rescue_g_per_kg: tuple
    rescue_overtreat: tuple
    rescue_after_eating_g: float
    iob_minutes: float
    site_fail_per_day: tuple
    site_fail_efficacy: tuple
    site_fail_hours: tuple
    loop_off_per_day: tuple
    loop_off_hours: tuple
    warmup_every_days: int
    warmup_hours: float
    bed_hour: tuple
    sleep_hours: tuple
    bed_jitter_min: float
    wake_on_low: dict
    wake_on_high: tuple
    wake_above_350: float
    portion_ref_kg: float
    settings_log_sd: float
    dose_bias: tuple
    correction_target: tuple
    low_bound: float
    high_bound: float
    # Additions beyond the original model; the defaults reproduce it (docs/synthetic/ADDITIONS.md).
    insulin_types: bool = False
    fiasp_share: dict = field(default_factory=lambda: {LOOP: 0.0, PUMP: 0.0, MDI: 0.0})
    lyumjev_share: dict = field(default_factory=lambda: {LOOP: 0.0, PUMP: 0.0, MDI: 0.0})
    regular_share: dict = field(default_factory=lambda: {LOOP: 0.0, PUMP: 0.0, MDI: 0.0})
    rescue_gut: bool = False
    insulin_action: bool = False
    action_sensitivity: tuple = (1.0, 0.0)   # median multiplier, log-scale SD per person
    action_speed: tuple = (1.0, 0.0)
    action_meal_doses: float = 1.0
    # Behaviour fitted on the correction statistic (docs/synthetic/ADDITIONS.md, section 6); the defaults keep grid 7.
    rescue_log_share: float = 0.5      # chance a rescue is logged
    correction_wait_share: float = 0.0  # people who hold a correction while glucose still rises or soon after a meal
    correction_wait_slope: float = 0.5  # mg/dL a minute over the last 15 minutes above which they hold it
    correction_after_meal_min: float = 0.0  # minutes after eating 10 g or more within which they hold it
    # Meal composition (docs/synthetic/ADDITIONS.md, section 7; synthetic.gpu.meals); all off reproduces grid 7.
    meal_composition: bool = False
    meal_kf: float = 0.02               # per g of fat above the Mayo meal's
    meal_kp: float = 0.004              # per g of protein
    meal_gut_floor: float = 0.5
    meal_reference: str = "body_weight"  # or "carbs": the Mayo composition in proportion to the meal's carbohydrate
    meal_fat_protein_log_sd: float = 0.3  # per-meal spread of fat and protein, correlated 0.7
    meal_fat_resistance: bool = False
    meal_protein_glucose: bool = False
    diet_types: bool = False
    diet_low_share: float = 0.07
    diet_very_low_share: float = 0.0075
    meal_speed_log_sd: float = 0.0      # per-meal log-normal speed of the gut
    breakfast_speed: float = 1.0   # 1: meal doses scaled fully by the template's over the body's correction factor
    # Carbohydrate logged through the bolus calculator (docs/synthetic/ADDITIONS.md, section 9); off reproduces grid 7,
    # where every meal is logged at the minute it is eaten, apart from its bolus.
    wizard_logging: bool = False
    wizard_share: dict = field(default_factory=lambda: {LOOP: 0.0, PUMP: 0.0, MDI: 0.0})   # bolused meals entered with the bolus
    late_log_share: dict = field(default_factory=lambda: {LOOP: 0.0, PUMP: 0.0, MDI: 0.0})  # meals logged alone, entered late
    alone_log_share: dict = field(default_factory=lambda: {LOOP: 1.0, PUMP: 1.0, MDI: 1.0})  # of the generator's logs, those kept without the calculator
    late_log_minutes: tuple = (15.0, 90.0)

    @classmethod
    def load(cls, path: Path | None = None, **overrides) -> "Life":
        """The behaviour section of the simulation YAML, with per-mode keys turned into LOOP, PUMP and MDI."""
        values = {**load_config(path)["behaviour"], **overrides}
        names = {v: k for k, v in MODE_NAMES.items()}
        for k, v in values.items():
            if isinstance(v, dict):
                v = {names[m]: tuple(x) if isinstance(x, list) else x for m, x in v.items()}
            elif isinstance(v, list):
                v = tuple(v)
            values[k] = v
        return cls(**values)


@dataclass
class Extra:
    mode: int
    la: np.ndarray            # (T,) long-acting insulin reaching the body, U/min (zeros off MDI)
    boluses: np.ndarray       # (T,) planned meal boluses after this module's timing, rounding and misses
    site_eff: np.ndarray      # (T,) fraction of pump insulin absorbed (ones off a failed site)
    site_start: np.ndarray    # (T,) bool, minute a site failure starts (the set change that ends it is in the loop)
    loop_on: np.ndarray       # (T // 5,) bool
    checks_p: float           # per 5-minute step
    stack: float              # share of insulin on board ignored
    pen: float
    rescue_g: float
    asleep: np.ndarray        # (T // 5,) bool
    prebed: np.ndarray        # (T // 5,) bool, the hours before bed
    gap: float                # minutes between corrections
    wake_low: float
    wake_high: float
    notice: float
    u: np.ndarray             # (T // 5, 6) uniforms: check, correction above 250, rescue size, rescue log, alarm, notice
    meals: np.ndarray = None  # (T,) g eaten, the plan's portions scaled to the body (the plan itself is not changed)
    logged: np.ndarray = None
    corr_target: float = 0.0  # set by fit_settings
    cf: float = 0.0
    bias: float = 1.0
    insulin_type: str = "template"   # "template" is the original model's insulin (insulin_types off)
    params: np.ndarray = None        # the body with its insulin type's absorption rates (None: the plan's own)
    tau: float = 0.0                 # minutes of absorption delay
    waits: bool = False              # holds corrections while glucose rises or soon after a meal
    diet: str = "standard"
    meal_gut: np.ndarray = None      # (T,) per-minute meal-composition arrays, None when off
    meal_si: np.ndarray = None
    meal_ra: np.ndarray = None
    meal_table: np.ndarray = None    # (meals, 4): minute, carbohydrate, fat, protein
    base_params: np.ndarray = None   # the body before its insulin action was scaled (None: no scaling)
    action: tuple = (1.0, 1.0)       # insulin sensitivity and speed multipliers


def _u(rng, r):
    return float(rng.uniform(*r))


def _la_kernel():
    """Minutes since a long-acting dose -> share of it absorbed in that minute (sums to 1)."""
    t = np.arange(26 * 60) / 60.0
    k = np.where(t < 3, t / 3, np.where(t < 18, 1.0, np.clip((26 - t) / 8, 0, None)))
    return k / k.sum()


KERNEL = _la_kernel()


def wizard_logs(p: BT.Plan, meals: np.ndarray, logged: np.ndarray, given: dict, mode: int, life: Life, T: int) -> np.ndarray:
    """The carbohydrate a person logs when most of it goes through the bolus calculator (ADDITIONS.md, section 9).

    Real records (MetaboNet, R.185 of the forecasting repository) carry most carb entries at the bolus's own
    five-minute step: 91 per cent on a pump without a loop, 51 with a loop, 38 on injections. The generator logs each
    meal at the minute it is eaten, apart from its bolus. Here a meal whose bolus was given is entered with that bolus,
    at the minute it was given, with the person's own count, at the mode's ``wizard_share``; any other meal is logged
    by the generator's own coin (``p.logged``), at the meal, or 15 to 90 minutes later at the mode's
    ``late_log_share``, keeping only the mode's ``alone_log_share`` of those logs (a pump user without a bolus rarely
    opens the calculator to log). So a missed bolus loses the calculator's entry too, and an unlogged meal goes with a
    missed bolus more often than chance. The draws come from a stream of their own, so nothing else about the person moves.
    """
    rng = np.random.default_rng([p.sim_seed, 71])
    delay = int(round(float(p.person.bolus_delay)))
    sigma = float(p.person.carb_count_sigma)
    out = np.zeros(T)
    wiz, late, alone = float(life.wizard_share[mode]), float(life.late_log_share[mode]), float(life.alone_log_share[mode])
    for mm in np.flatnonzero(meals):
        counted = float(logged[mm]) if logged[mm] > 0 else max(float(meals[mm]) * float(np.exp(rng.normal(0.0, sigma))), 0.0)
        b = given.get(int(mm) + delay)
        if b is not None and rng.random() < wiz:
            out[b] += round(counted)
        elif logged[mm] > 0 and rng.random() < alone:
            at = int(mm) + (int(rng.uniform(*life.late_log_minutes)) if rng.random() < late else 0)
            if at < T:
                out[at] += logged[mm]
    return out


def plan_life(p: BT.Plan, tuning, life: Life, days: int, seed: int) -> Extra:
    T = days * DAY
    rng = np.random.default_rng([p.sim_seed, 41])
    if p.loop:
        mode = LOOP
    else:
        mode = MDI if rng.random() < life.mdi_share_of_open else PUMP
    # Portions follow energy need, which grows with body weight to the power 0.75 (the generator gives a child an
    # adult's portions: a median largest meal of 2.5 g/kg against 1.0 for adults, and 59 % of children above 400).
    portion = float(np.clip((float(p.params[0]) / life.portion_ref_kg) ** 0.75, 0.35, 1.3))
    diet = "standard"
    if life.diet_types:
        diet = ME.draw_diet(np.random.default_rng([p.sim_seed, 67]), life.diet_low_share, life.diet_very_low_share)
    carb_factor = ME.DIETS[diet][3]
    meals, logged = p.meals * portion * carb_factor, p.logged * portion * carb_factor
    # Late meal boluses, for everyone.
    late_share = _u(rng, life.late_bolus_share)
    pen = float(rng.choice(life.pen_step)) if mode == MDI else 0.0
    extra_miss = _u(rng, life.mdi_extra_miss) if mode == MDI else 0.0
    bol = np.zeros(T)
    given = {}                                      # planned bolus minute -> the minute it was given
    for m in np.flatnonzero(p.boluses):
        m_plan = int(m)
        dose = float(p.boluses[m]) * portion * carb_factor
        if mode == MDI:
            if rng.random() < extra_miss:
                continue
            m = m + int(rng.uniform(*life.mdi_timing))
            dose = round(dose / pen) * pen
        if rng.random() < late_share:
            m = m + int(rng.uniform(15, 60))
        if 0 <= m < T and dose > 0:
            bol[m] += dose
            given[m_plan] = int(m)
    if life.wizard_logging:
        logged = wizard_logs(p, meals, logged, given, mode, life, T)
    la = np.zeros(T)
    if mode == MDI:
        need = p.sched * DAY                                     # U a day the schedule would have given
        titr = float(np.exp(rng.normal(0, life.la_titration_log_sd)))
        split = rng.random() < life.la_split_share
        hour = _u(rng, life.la_time_hour)
        forget, late = _u(rng, life.la_forget), _u(rng, life.la_late)
        times = [(hour, 1.0)] if not split else [(hour, 0.5), (hour - 12.0, 0.5)]
        # One dose before the stay starts, so the first day has insulin on board.
        for day in range(-1, days):
            for h, share in times:
                if rng.random() < forget:
                    continue
                at = int((day * 24 + h + (rng.uniform(1, 5) if rng.random() < late else 0.0)) * 60)
                d = need[max(day, 0)] * share * titr
                d = round(d / pen) * pen * float(np.exp(rng.normal(0, life.la_absorption_log_sd)))
                lo, hi = max(at, 0), min(at + len(KERNEL), T)
                if hi > lo:
                    la[lo:hi] += d * KERNEL[lo - at: hi - at]
    site_eff = np.ones(T)
    site_start = np.zeros(T, bool)
    if mode != MDI:
        rate = _u(rng, life.site_fail_per_day)
        for _ in range(rng.poisson(rate * days)):
            s = int(rng.integers(0, T))
            e = min(T, s + int(_u(rng, life.site_fail_hours) * 60))
            site_eff[s:e] = np.minimum(site_eff[s:e], _u(rng, life.site_fail_efficacy))
            site_start[s] = True
    loop_on = np.ones(T // STEP, bool)
    if mode == LOOP:
        first = int(rng.integers(0, life.warmup_every_days * DAY))
        for s in range(first, T, life.warmup_every_days * DAY):
            loop_on[s // STEP: (s + int(life.warmup_hours * 60)) // STEP] = False
        for _ in range(rng.poisson(_u(rng, life.loop_off_per_day) * days)):
            s = int(rng.integers(0, T)) // STEP
            loop_on[s: s + int(_u(rng, life.loop_off_hours) * 12)] = False
    asleep = np.zeros(T // STEP, bool)
    bed, length = _u(rng, life.bed_hour), _u(rng, life.sleep_hours)
    for day in range(-1, days):
        s = int((day * 24 + bed) * 60 + rng.normal(0, life.bed_jitter_min)) // STEP
        asleep[max(s, 0): max(s + int(length * 12), 0)] = True
    checks = _u(rng, life.checks_per_day[mode])
    # Awake time is about two thirds of the day, so the day's checks fall into it.
    checks = checks * DAY / max(DAY - length * 60, 1.0)
    prebed = np.zeros_like(asleep)
    k = int(life.prebed_hours * 12)
    prebed[:-k] = asleep[k:] & ~asleep[:-k]
    kind, body, tau = "template", None, 0.0
    if life.insulin_types:
        # A stream of its own, so every other draw, and with it every person, stays as it was.
        kind = IN.draw_type(np.random.default_rng([p.sim_seed, 53]), life.fiasp_share[mode], life.lyumjev_share[mode],
                            life.regular_share[mode])
        body, tau = IN.apply_type(p.params, kind, pump=mode != MDI)
    base, action = None, (1.0, 1.0)
    if life.insulin_action:
        action = IN.draw_action(np.random.default_rng([p.sim_seed, 59]), life.action_sensitivity, life.action_speed)
        base = body if body is not None else p.params
        body = IN.apply_action(base, *action)
    waits = bool(np.random.default_rng([p.sim_seed, 61]).random() < life.correction_wait_share)
    mg = msi = mra = mtab = None
    if (life.meal_composition or life.meal_fat_resistance or life.meal_protein_glucose or life.diet_types
            or life.meal_speed_log_sd > 0):
        mg, msi, mra, mtab = ME.plan_meals(meals, float(p.params[0]), life, np.random.default_rng([p.sim_seed, 71]),
                                           diet)
    return Extra(diet=diet, meal_gut=mg, meal_si=msi, meal_ra=mra, meal_table=mtab, waits=waits, insulin_type=kind, params=body, tau=tau, base_params=base, action=action, meals=meals, logged=logged, notice=_u(rng, life.low_notice), asleep=asleep, prebed=prebed, gap=float(life.correction_gap_min[mode]), wake_low=_u(rng, life.wake_on_low[mode]), wake_high=_u(rng, life.wake_on_high),
                 mode=mode, la=la, boluses=bol, site_eff=site_eff, site_start=site_start, loop_on=loop_on,
                 checks_p=checks / (DAY / STEP), stack=_u(rng, life.stack[mode]), pen=pen,
                 rescue_g=float(np.clip(_u(rng, life.rescue_g_per_kg) * float(p.params[0]), 8.0, 35.0)), u=rng.random((T // STEP, 6)))


@torch.no_grad()
def bodies(plans, extras):
    """Each person's parameter vector, with their insulin type's absorption rates where they have one."""
    if extras is None:
        return [p.params for p in plans]
    return [x.params if x.params is not None else p.params for p, x in zip(plans, extras)]


def taus(extras):
    """Each person's insulin absorption delay, or None when no person has an insulin type (the original model)."""
    if extras is None or all(x.insulin_type == "template" for x in extras):
        return None
    return np.array([x.tau for x in extras])


def titrate(plans, device="cuda", dtype=torch.float32, hours=6, extras=None):
    """Each body's correction factor (mg/dL per U) at raised glucose and carb ratio (g per U): an untouched arm, a
    meal of 1.5 g/kg at minute 0, and the same meal with 1 U, all at the scheduled basal. With ``extras``, each body
    has its insulin type."""
    B = len(plans)
    t = lambda a: torch.as_tensor(np.stack(a), dtype=dtype, device=device)  # noqa: E731
    tau = taus(extras)
    pts = U.Patients(t(bodies(plans, extras)).repeat(3, 1), t([p.x0 for p in plans]).repeat(3, 1), 16,
                     tau=None if tau is None else t(tau).repeat(3))
    basal = t([p.sched[0] for p in plans]).repeat(3)
    grams = t([1.5 * float(p.params[0]) for p in plans])
    zero = torch.zeros(3 * B, dtype=dtype, device=device)
    g = []
    for minute in range(hours * 60):
        cho, ins = zero.clone(), basal.clone()
        if minute == 0:
            cho[B:] = grams.repeat(2)
            ins[2 * B:] += 1.0
        pts.step(cho, ins)
        if minute % STEP == STEP - 1:
            g.append(pts.gsub())
    g = torch.stack(g, 1)
    ctrl, meal, both = g[:B], g[B: 2 * B], g[2 * B:]
    cf = (meal - both)[:, 48:].mean(1).clamp(min=5.0)           # four to six hours on
    rise = (meal - ctrl)[:, 36:60].mean(1).clamp(min=1.0)       # three to five hours on
    cr = (grams * cf / rise).clamp(2.0, 80.0)
    return cf.cpu().numpy(), cr.cpu().numpy(), (meal.max(1).values).cpu().numpy()


def fit_settings(plans, extras, life: Life, device="cuda"):
    """Give each person settings measured on their own body (:func:`titrate`), with a per-person error; rescale the
    meal boluses from the template's carb ratio to theirs."""
    cf, cr, peak = titrate(plans, device, extras=extras)
    # With insulin action scaled, a person's meal doses are titrated to their body: scaled by the ratio of the
    # template's correction factor to their own (a person whose insulin acts twice as strongly doses half).
    ratio = np.ones(len(plans))
    if any(x.base_params is not None for x in extras):
        before = [dataclasses.replace(x, params=x.base_params if x.base_params is not None else x.params) for x in extras]
        cf_before, _, _ = titrate(plans, device, extras=before)
        ratio = (cf_before / cf) ** life.action_meal_doses
    for p, x, cf_b, cr_b, k in zip(plans, extras, cf, cr, ratio):
        rng_b = np.random.default_rng([p.sim_seed, 47])
        x.bias = float(rng_b.uniform(*life.dose_bias))
        x.corr_target = float(rng_b.uniform(*life.correction_target)) if x.mode != LOOP else float(p.target[0])
        rng = np.random.default_rng([p.sim_seed, 43])
        cf_p = float(cf_b) * float(np.exp(rng.normal(0, life.settings_log_sd)))
        cr_p = float(cr_b) * float(np.exp(rng.normal(0, life.settings_log_sd)))
        # Meal doses keep the template's carb ratio, which a loop calibration showed covers these bodies' meals (a ratio built
        # from the high-glucose correction factor under-dosed them: injections averaged 187 mg/dL against Livia's
        # 137), times the person's titration error and dose bias.
        x.boluses = x.boluses * float(np.exp(rng.normal(0, life.settings_log_sd))) * x.bias * float(k)
        if x.pen:
            x.boluses = np.round(x.boluses / x.pen) * x.pen
        x.cf = cf_p
        x.cf_true, x.cr_true, x.cr = float(cf_b), float(cr_b), cr_p
    return plans, extras


class LifeBatch(BT.Batch):
    """``generator_behaviour.Batch`` with this module's behaviour in the minute loop."""

    def __init__(self, plans, extras, tuning, life: Life, days, device="cuda", dtype=torch.float32, substeps=16,
                 compile=False):
        super().__init__(plans, tuning, days, device, dtype, substeps, compile)
        t = lambda a: torch.as_tensor(np.stack(a), dtype=dtype, device=device)  # noqa: E731
        self.life = life
        self.extras_ = extras
        tau = taus(extras)
        if tau is not None or life.rescue_gut or any(x.params is not None for x in extras):
            # The bodies with their insulin types, scaled insulin action and the rescue gut; the plan's own otherwise.
            self.pts = U.Patients(t(bodies(plans, extras)), t([p.x0 for p in plans]), substeps,
                                  tau=None if tau is None else t(tau), rescue_gut=life.rescue_gut)
            if compile:
                self.pts.compile()
        self.rescue = torch.zeros(len(plans), days * DAY, dtype=dtype, device=device) if life.rescue_gut else None
        self.mode = torch.as_tensor([x.mode for x in extras], device=device)
        self.loop = self.mode == LOOP
        self.pend = t([x.boluses for x in extras])
        self.cf = t([x.cf for x in extras])
        self.meals, self.logged = t([x.meals for x in extras]), t([x.logged for x in extras])
        self.la_cpu = np.stack([x.la for x in extras]).astype(np.float32)
        self.meal_on = any(x.meal_gut is not None for x in extras)
        if self.meal_on:
            T = days * DAY
            one = np.ones(T, np.float32)
            self.meal_cpu = [np.stack([(getattr(x, k) if getattr(x, k) is not None else (one if k != "meal_ra" else 0 * one))
                                       for x in extras]).astype(np.float32) for k in ("meal_gut", "meal_si", "meal_ra")]
        self.eff_cpu = np.stack([x.site_eff for x in extras]).astype(np.float32)
        self.start_cpu = np.stack([x.site_start for x in extras])
        self.loop_on = torch.as_tensor(np.stack([x.loop_on for x in extras]), device=device)
        self.checks_p, self.stack = t([x.checks_p for x in extras]), t([x.stack for x in extras])
        self.pen, self.rescue_g = t([x.pen for x in extras]), t([x.rescue_g for x in extras])
        self.u2 = t([x.u for x in extras])
        self.asleep = torch.as_tensor(np.stack([x.asleep for x in extras]), device=device)
        self.prebed = torch.as_tensor(np.stack([x.prebed for x in extras]), device=device)
        self.gap = t([x.gap for x in extras])
        self.ctarget, self.bias = t([x.corr_target for x in extras]), t([x.bias for x in extras])
        self.wake_low, self.wake_high = t([x.wake_low for x in extras]), t([x.wake_high for x in extras])
        self.notice = t([x.notice for x in extras])

    @torch.no_grad()
    def run(self) -> dict:
        tun, life, B, T = self.tuning, self.life, self.meals.size(0), self.days * DAY
        n = T // STEP
        dev, dt = self.dev, self.dt
        z = lambda: torch.zeros(B, n, dtype=dt, device=dev)  # noqa: E731
        cgm_out, gsub_out, ins_out, carb_out, log_out = z(), z(), z(), z(), z()
        bol_out, res_out = z(), z()
        g0 = self.pts.gsub()
        hist = torch.stack([g0] * 4, 1)
        hlen = 1
        never = torch.full((B,), -10_000, device=dev)
        last_corr, last_res, last_auto = never.clone(), never.clone(), never.clone()
        last_meal = never.clone()
        waits = torch.as_tensor([x.waits for x in self.extras_], device=dev)
        iob = torch.zeros(B, dtype=dt, device=dev)
        eaten = torch.zeros(B, dtype=dt, device=dev)          # carbs eaten in about the last 20 minutes
        eat_decay = math.exp(-STEP / 20.0)
        decay = math.exp(-STEP / life.iob_minutes)
        set_ok = torch.ones(B, dtype=torch.bool, device=dev)     # False from a site failure until the set is changed
        lo_seen = torch.full((B,), 1e9, dtype=dt, device=dev)
        hi_seen = torch.full((B,), -1e9, dtype=dt, device=dev)
        reading = torch.zeros(B, dtype=dt, device=dev)
        maxmul = float(tun.loop_max_basal_multiple)
        pump = self.mode != MDI
        zero = torch.zeros(B, dtype=dt, device=dev)
        chunk = None
        rate = self.sched[:, 0].clone()
        for minute in range(T):
            step, day = minute // STEP, minute // DAY
            if minute % DAY == 0:
                sl = slice(minute, minute + DAY)
                chunk = (torch.as_tensor(self.mult_cpu[:, sl], device=dev),
                         torch.as_tensor(self.bout_cpu[:, sl], device=dev),
                         torch.as_tensor(self.la_cpu[:, sl], device=dev, dtype=dt),
                         torch.as_tensor(self.eff_cpu[:, sl], device=dev, dtype=dt),
                         torch.as_tensor(self.start_cpu[:, sl], device=dev))
            target, sched = self.target[:, day], self.sched[:, day]
            if minute % self.st == 0:
                reading = torch.clamp(self.pts.gsub() + self.noise[:, minute // self.st], self.smin, self.smax)
            if minute % STEP == 0:
                g = self.pts.gsub()
                gsub_out[:, step] = g
                lo_seen, hi_seen = torch.minimum(lo_seen, g), torch.maximum(hi_seen, g)
                cgm = torch.clamp(reading, up.CGM_MIN, up.CGM_MAX)
                hist = torch.cat([hist[:, 1:], cgm[:, None]], 1)
                hlen = min(hlen + 1, 4)
                slope = (hist[:, 3] - hist[:, 0]) / 15.0 if hlen >= 4 else torch.zeros_like(cgm)
                eventual = cgm + 30.0 * slope
                looped = torch.where(torch.minimum(cgm, eventual) < 75.0, zero,
                                     torch.minimum(torch.clamp(sched + (eventual - target) / self.cf / 30.0, min=0.0),
                                                   sched * maxmul))
                rate = torch.where(self.loop & self.loop_on[:, step], looped, torch.where(pump, sched, zero))
                u = self.u2[:, step]
                iob = iob * decay
                # Corrections: when the person looks, above their threshold; above 250 most looks correct, above
                # 300 every look does and a pump user changes the set.
                # Asleep, only an alarm wakes the person; awake, they look now and then, and always above 300.
                woken = ((cgm < 55) & (u[:, 4] < self.wake_low)) | ((cgm > 300) & (u[:, 4] < self.wake_high)) \
                    | ((cgm > 350) & (u[:, 4] < life.wake_above_350))
                awake = ~self.asleep[:, step] | woken
                looks = awake & ((u[:, 0] < self.checks_p) | (cgm > 300))
                want = (cgm > self.thr) & ((cgm > 250) & (u[:, 1] < life.p_correct_above_250) | (cgm > 300)
                                           | (cgm <= 250))
                # Above 300 and not falling, a person corrects again after an hour; above 350 they no longer
                # subtract the insulin still acting, since what they gave plainly is not enough.
                gap = torch.where((cgm > 300) & (slope >= 0), torch.full_like(self.gap, 60.0), self.gap)
                corr = looks & want & (minute - last_corr > gap)
                if life.correction_wait_share > 0:
                    # Some people hold a correction while glucose still rises or soon after a meal, unless above 300.
                    hold = waits & (cgm <= 300) & ((slope > life.correction_wait_slope)
                                                   | (minute - last_meal < life.correction_after_meal_min))
                    corr = corr & ~hold
                ignore = torch.where(cgm > 350, torch.ones_like(self.stack), self.stack)
                dose = torch.clamp(self.bias * self.dose * (cgm - self.ctarget) / self.cf - (1 - ignore) * iob, min=0.0)
                dose = torch.where(self.prebed[:, step], dose * life.prebed_factor, dose)
                dose = torch.where(self.pen > 0, torch.round(dose / self.pen.clamp(min=1e-6)) * self.pen, dose)
                corr = corr & (dose > 0)
                self.pend[:, minute] += torch.where(corr, dose, zero)
                last_corr = torch.where(corr, minute, last_corr)
                set_ok = set_ok | (pump & (cgm > 300) & looks)
                if hlen >= 4:
                    ab = self.loop & self.loop_on[:, step] & (self.auto > 0) & (slope > 0.3) & (eventual > 170.0) \
                        & (minute - last_auto >= 15)
                    # Floored at 0, as in the generator (uva_padova.py, its automatic bolus): with a target above 170 (illness
                    # raises it by 15) a prediction between 170 and the target gave a negative bolus, which drove the
                    # subcutaneous insulin below zero, where simglucose freezes it: no insulin reached the body again.
                    amount = torch.clamp(self.auto * (eventual - target) / self.cf, min=0.0, max=0.6)
                    self.pend[:, minute] += torch.where(ab, amount, zero)
                    last_auto = torch.where(ab, minute, last_auto)
                # Lows: eat below 70 (again after 15 minutes if still low); below 55 at once.
                # A first rescue below 70; another only after 15 minutes and if glucose is not already rising (the
                # sensor lags, and eating every 15 minutes regardless overshoots); below 55 again after 10 minutes.
                first = minute - last_res >= 45
                again = (minute - last_res >= 15) & (slope <= 0.0)
                just_ate = eaten > life.rescue_after_eating_g
                # A low between 55 and 70 is noticed only now and then (no alarm yet); below 55 the alarm sounds.
                noticed = (cgm < 55) | (u[:, 5] < self.notice)
                res = awake & ((((cgm < 70) & (first | again)) & ~just_ate & noticed)
                               | ((cgm < 55) & (minute - last_res >= 10) & (slope <= 0.5)))
                grams = self.rescue_g * (life.rescue_overtreat[0] + (life.rescue_overtreat[1] - life.rescue_overtreat[0]) * u[:, 2])
                (self.rescue if self.rescue is not None else self.meals)[:, minute] += torch.where(res, grams, zero)
                res_out[:, step] += torch.where(res, grams, zero)
                self.logged[:, minute] += torch.where(res & (u[:, 3] < life.rescue_log_share), grams, zero)
                last_res = torch.where(res, minute, last_res)
                cgm_out[:, step] = cgm
            mult, bout, la, eff, starts = (c[:, minute % DAY] for c in chunk)
            set_ok = set_ok & ~starts
            self.pts.set_varying(mult)
            if self.meal_on:
                if minute % DAY == 0:
                    mchunk = [torch.as_tensor(a[:, minute:minute + DAY], device=dev, dtype=dt) for a in self.meal_cpu]
                g_, s_, r_ = (c[:, minute % DAY] for c in mchunk)
                self.pts.set_meal(g_, s_, r_)
            eff = torch.where(set_ok, torch.ones_like(eff), eff)
            delivered = torch.where(bout & pump, zero, rate)
            bolus = self.pend[:, minute]
            iob = iob + bolus
            insulin = torch.where(pump, (delivered + bolus) * eff, bolus + la)
            eat = self.meals[:, minute]
            if self.rescue is None:
                self.pts.step(eat, insulin)
            else:
                self.pts.step(eat, insulin, self.rescue[:, minute])
                eat = eat + self.rescue[:, minute]
            ins_out[:, step] += insulin
            bol_out[:, step] += torch.where(pump, bolus * eff, bolus)
            carb_out[:, step] += eat
            eaten = eaten + eat
            last_meal = torch.where(self.meals[:, minute] >= 10.0, minute, last_meal)
            if minute % STEP == STEP - 1:
                eaten = eaten * eat_decay
            log_out[:, step] += self.logged[:, minute]
        bad = (lo_seen < life.low_bound) | (hi_seen > life.high_bound)
        return {"cgm": cgm_out, "gsub": gsub_out, "ins": ins_out, "carb": carb_out, "logged": log_out,
                "bolus": bol_out, "rescue": res_out, "mode": self.mode, "out_of_bounds": bad, "gsub_min": lo_seen, "gsub_max": hi_seen}
