"""The generator's behaviour (meals, boluses, the loop, corrections, rescues) on the GPU, around ``synthetic.gpu.patient``.

``glucose_synthetic``'s ``simulate_person`` runs one person a minute at a time on the CPU: the patient's equations,
and around them what the person and their pump decide. ``synthetic.gpu.patient`` already runs the equations for a batch of
people on the GPU; this module adds the decisions, so a whole population runs as one batch.

The work is split where the CPU loop splits it:

- **The plan** (:func:`plan`, NumPy, on the CPU): everything ``simulate_person`` draws before its minute loop, by
  the generator's own functions and in its order: the person, their body, the long-stay terms (``build_stay``), the
  meals (``meal_plan``), the planned boluses and what is logged. It also takes the sensor's noise in advance, which
  ``simglucose`` draws independently of the body, so the GPU sees the very noise the CPU sensor would add.
- **The minute loop** (:class:`Batch`, PyTorch): every five minutes the reading, the loop's basal, corrections,
  automatic boluses and rescue carbs, exactly as ``simulate_person`` writes them; every minute the five varying
  parameters and one step of the patient.

Two things cannot be shared with the CPU loop, and both are named rather than hidden. The CPU loop draws its
in-loop coin flips (does this person correct now, do they log the rescue) from the same generator as the meals,
only when the condition holds; the GPU draws them from a tape of uniforms (``u``), one pair per five minutes.
:func:`cpu_run` runs the CPU loop either way, ``mode="original"`` (must equal ``simulate_person`` exactly) or
``mode="tape"`` (the GPU's draws), so the check is two steps: original equals the generator, tape equals the GPU.
And the GPU integrates with fixed Runge-Kutta steps, not SciPy's adaptive solver, so a reading near a decision
threshold can land on the other side; ``synthetic.gpu.parity`` reports the first minute two runs decide differently.

Outputs per person: the sensor reading and the noise-free subcutaneous glucose every five minutes, insulin
delivered and carbs eaten and logged per five minutes.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from synthetic.gpu import patient as U
from synthetic.generators import uva_padova as up


def _person(index: int, seed: int, tuning):
    """Person ``index`` of a population: the generator's own draw of the person, their jittered body, their
    meal-absorption quest and the seed of their simulation."""
    rng = np.random.default_rng([seed, index])
    patients, quests, names = up._tables()
    person = up.sample_person(rng, tuning, names)
    params = up.scale_gut(up.jitter_params(patients.loc[person.base_name], rng, tuning.jitter_sigma), tuning.gut_scale)
    sim_seed = int(rng.integers(1, 2**31 - 1))
    return person, params, quests.loc[person.base_name], sim_seed

STEP = up.STEP_MIN
DAY = up.MINUTES_PER_DAY


@dataclass
class Plan:
    """One person's stay, drawn on the CPU. Minute arrays have ``days * 1440`` entries."""

    index: int
    params: np.ndarray            # (32,) in patient.PARAMS order
    x0: np.ndarray                # (13,) the patient's initial state
    loop: bool
    target: np.ndarray            # (days,) mg/dL, the day's loop target
    sched: np.ndarray             # (days,) U/min, the day's scheduled basal
    cf: float
    correction_threshold: float
    dose_factor: float
    autobolus_share: float
    meals: np.ndarray             # (T,) g eaten, announced at that minute
    boluses: np.ndarray           # (T,) U planned at that minute (meal boluses)
    logged: np.ndarray            # (T,) g written down
    mult: np.ndarray              # (T, 5) multipliers of kp1, Vmx, Fsnc, ka1, ka2
    bout: np.ndarray              # (T,) bool, basal suspended for exercise
    noise: np.ndarray             # (T // sample_time + 1,) the sensor's additive noise at each of its samples
    u: np.ndarray                 # (T // 5, 2) uniforms for the correction and the rescue-log coin flips
    sim_seed: int
    person: object = None
    quest: object = None
    params_series: object = None
    rng_after_plan: object = None  # the generator's own rng, positioned where its minute loop starts drawing


def _sensor(tuning, sim_seed):
    _, _, CGMSensor = up._simglucose()
    return CGMSensor.withName(tuning.sensor, seed=sim_seed)


def plan(index: int, seed: int, tuning, days: int, gut_range=None) -> Plan:
    """Everything ``simulate_person`` draws before its minute loop, by its own functions, in its order."""
    person, params, quest, sim_seed = _person(index, seed, tuning)
    if gut_range:
        gut = float(np.random.default_rng([seed, index, 13]).uniform(*gut_range))
        params = up.scale_gut(params, gut)
    _, T1DPatient, _ = up._simglucose()
    x0 = np.array(T1DPatient(params, seed=sim_seed).state, dtype=float)
    rng = np.random.default_rng(sim_seed)
    held = up.build_stay(rng, days, tuning, start=None, start_weekday=0)
    sched_u_min = float(params.u2ss * params.BW / 6000.0) * person.basal_factor
    cr, cf = float(quest.CR), float(quest.CF)
    T = days * DAY
    meals_d = up.meal_plan(rng, person, tuning, days, 0, start=None)
    illness_on = tuning.illness_per_30d > 0.0
    # The planned boluses and logs: simulate_person's loop over the meal plan, copied line for line.
    boluses: dict[int, float] = {}
    logged: dict[int, float] = {}
    for minute, grams in meals_d.items():
        counted = max(grams * float(np.exp(rng.normal(0.0, person.carb_count_sigma))), 0.0)
        if rng.random() < person.log_prob:
            logged[minute] = logged.get(minute, 0.0) + round(counted)
        miss_p = person.miss_bolus_prob
        meal_day = minute // DAY
        if illness_on and 0 <= meal_day < days and bool(held.illness[meal_day]):
            miss_p = min(0.95, miss_p + tuning.illness_miss)
        elif tuning.season_miss != 0.0 and 0 <= meal_day < days:
            miss_p = float(np.clip(miss_p * (1.0 + tuning.season_miss * float(held.cold[meal_day])), 0.0, 0.95))
        if rng.random() >= miss_p:
            at = minute + int(round(person.bolus_delay))
            boluses[at] = boluses.get(at, 0.0) + person.dose_factor * counted / cr

    def dense(d):
        a = np.zeros(T)
        for m, v in d.items():
            if 0 <= m < T:
                a[m] += v
        return a

    # The day's target and scheduled basal, as the minute loop computes them.
    need_on = (tuning.need_target_sd > 0.0 or tuning.need_basal_log_sd > 0.0 or tuning.cycle_28_amplitude > 0.0
               or tuning.season_amplitude > 0.0)
    target = np.empty(days); sched = np.empty(days)
    for day in range(days):
        if need_on or (illness_on and tuning.illness_target != 0.0 and bool(held.illness[day])):
            offset = float(held.target_offset[day]) if need_on else 0.0
            if illness_on and bool(held.illness[day]):
                offset += tuning.illness_target
            target[day] = float(np.clip(person.target + offset, tuning.need_target_floor, up.TARGET_MAX))
            sched[day] = sched_u_min * (float(held.basal_multiplier[day]) if need_on else 1.0)
        else:
            target[day] = person.target
            sched[day] = sched_u_min
    # The five varying parameters per minute, as multipliers of their base values.
    mult = np.ones((T, 5))
    minutes = np.arange(T)
    day_of = minutes // DAY
    move_production = tuning.egp_circadian != 0.0 or illness_on
    if move_production:
        ill = np.where(illness_on & held.illness[day_of].astype(bool), tuning.illness_kp1, 1.0) if illness_on else 1.0
        if tuning.season_dawn_gain != 0.0 or tuning.season_dawn_minutes != 0.0:
            cold = held.cold[day_of]
            amp = np.minimum(tuning.egp_circadian * (1.0 + tuning.season_dawn_gain * cold), 0.999)
            phase = tuning.season_dawn_minutes * cold
        else:
            amp, phase = tuning.egp_circadian, 0.0
        shifted = ((minutes % DAY).astype(float) - phase) % 1440.0
        circ = 1.0 + amp * np.sin(2.0 * np.pi * shifted / 1440.0)
        mult[:, 0] = circ * ill
    act = held.activity
    if illness_on or act is not None:
        v = np.where(illness_on & held.illness[day_of].astype(bool), tuning.illness_vmx, 1.0) if illness_on else np.ones(T)
        if act is not None:
            v = v * np.where(act[:T] == up._AFTER, tuning.exercise_vmx, 1.0)
        mult[:, 1] = v
    bout = (act[:T] == up._BOUT) if act is not None else np.zeros(T, bool)
    if act is not None:
        mult[:, 2] = np.where(bout, 1.0 + tuning.exercise_fsnc, 1.0)
        if tuning.season_fsnc != 0.0:
            mult[:, 2] = np.where(bout, mult[:, 2], 1.0 + tuning.season_fsnc * held.cold[day_of])
    elif tuning.season_fsnc != 0.0:
        mult[:, 2] = 1.0 + tuning.season_fsnc * held.cold[day_of]
    if tuning.site_ka_log_sd > 0.0 or tuning.season_site != 0.0:
        mult[:, 3] = held.site_ka[day_of]
        mult[:, 4] = held.site_ka[day_of]
    sensor = _sensor(tuning, sim_seed)
    st = int(sensor.sample_time)
    noise = np.array([next(sensor._noise_generator) for _ in range(T // st + 1)])
    u = np.random.default_rng([sim_seed, 23]).random((T // STEP, 2))
    pvec = np.array([float(params[n]) for n in U.PARAMS])
    return Plan(index=index, params=pvec, x0=x0, loop=bool(person.loop), target=target, sched=sched, cf=cf,
                correction_threshold=float(person.correction_threshold), dose_factor=float(person.dose_factor),
                autobolus_share=float(person.autobolus_share), meals=dense(meals_d), boluses=dense(boluses),
                logged=dense(logged), mult=mult, bout=bout, noise=noise, u=u, sim_seed=sim_seed, person=person,
                quest=quest, params_series=params, rng_after_plan=rng)


def cpu_run(p: Plan, tuning, days: int, mode: str = "tape") -> dict:
    """``simulate_person``'s minute loop on the CPU, driven by a plan. ``mode="original"`` draws the coin flips
    from the generator's own rng, as ``simulate_person`` does (its readings must equal the generator's exactly);
    ``mode="tape"`` takes them from the plan's tape, as the GPU does. The varying parameters are set from the
    plan's multipliers, which equal the generator's own values (``synthetic.gpu.parity`` checks the readings)."""
    Action, T1DPatient, _ = up._simglucose()
    rng = p.rng_after_plan if mode == "original" else None
    # simglucose's patient keeps a reference to its table and the loop writes the varying parameters into it,
    # so every run takes its own copy (a shared table carries the last run's values into the next).
    patient = T1DPatient(p.params_series.copy(), seed=p.sim_seed)
    sensor = _sensor(tuning, p.sim_seed)
    base = {n: float(getattr(patient._params, n)) for n in U.VARYING}
    T = days * DAY
    n = T // STEP
    meals = p.meals.copy(); logged = p.logged.copy(); pend = p.boluses.copy()
    cgm_out = np.full(n, np.nan); gsub_out = np.full(n, np.nan)
    ins_out = np.zeros(n); carb_out = np.zeros(n); log_out = np.zeros(n)
    cgm = float(patient.observation.Gsub)
    history = [cgm]
    rate = p.sched[0]
    last_correction = last_rescue = last_auto = -10_000

    def coin(minute, k):
        return rng.random() if rng is not None else p.u[minute // STEP, k]

    for minute in range(T):
        step = minute // STEP
        day = minute // DAY
        target, sched = p.target[day], p.sched[day]
        if minute % STEP == 0:
            gsub_out[step] = float(patient.observation.Gsub)
            cgm = float(np.clip(sensor.measure(patient), up.CGM_MIN, up.CGM_MAX))
            history.append(cgm)
            if len(history) > 4:
                del history[0]
            if p.loop:
                slope = (history[-1] - history[-4]) / 15.0 if len(history) >= 4 else 0.0
                eventual = cgm + 30.0 * slope
                if min(cgm, eventual) < 75.0:
                    rate = 0.0
                else:
                    rate = float(np.clip(sched + (eventual - target) / p.cf / 30.0, 0.0,
                                         sched * tuning.loop_max_basal_multiple))
            else:
                rate = sched
            if cgm > p.correction_threshold and minute - last_correction > 180 and coin(minute, 0) < 0.5:
                pend[minute] += p.dose_factor * (cgm - target) / p.cf
                last_correction = minute
            if p.autobolus_share > 0.0 and len(history) >= 4:
                slope = (history[-1] - history[-4]) / 15.0
                eventual = cgm + 30.0 * slope
                if slope > 0.3 and eventual > 170.0 and minute - last_auto >= 15:
                    pend[minute] += min(p.autobolus_share * (eventual - target) / p.cf, 0.6)
                    last_auto = minute
            if cgm < tuning.rescue_below and minute - last_rescue > 45:
                meals[minute] += tuning.rescue_carb_grams
                if coin(minute, 1) < 0.5:
                    logged[minute] += tuning.rescue_carb_grams
                last_rescue = minute
            cgm_out[step] = cgm
        else:
            sensor.measure(patient)
        for i, name in enumerate(U.VARYING):
            setattr(patient._params, name, base[name] * p.mult[minute, i])
        delivered = 0.0 if p.bout[minute] else rate
        patient.step(Action(CHO=meals[minute], insulin=delivered + pend[minute]))
        ins_out[step] += delivered + pend[minute]
        carb_out[step] += meals[minute]
        log_out[step] += logged[minute]
    return {"cgm": cgm_out, "gsub": gsub_out, "ins": ins_out, "carb": carb_out, "logged": log_out}


class Batch:
    """A batch of planned people stepped together on one device."""

    def __init__(self, plans: list[Plan], tuning, days: int, device="cuda", dtype=torch.float32, substeps=16,
                 compile=False):
        self.tuning, self.days, self.dev, self.dt = tuning, days, device, dtype
        t = lambda a: torch.as_tensor(np.stack(a), dtype=dtype, device=device)  # noqa: E731
        self.pts = U.Patients(t([p.params for p in plans]), t([p.x0 for p in plans]), substeps)
        if compile:
            self.pts.compile()
        self.loop = torch.as_tensor([p.loop for p in plans], device=device)
        self.target, self.sched = t([p.target for p in plans]), t([p.sched for p in plans])
        self.cf = t([p.cf for p in plans]); self.thr = t([p.correction_threshold for p in plans])
        self.dose = t([p.dose_factor for p in plans]); self.auto = t([p.autobolus_share for p in plans])
        self.meals, self.pend, self.logged = t([p.meals for p in plans]), t([p.boluses for p in plans]), t([p.logged for p in plans])
        self.noise, self.u = t([p.noise for p in plans]), t([p.u for p in plans])
        self.mult_cpu = np.stack([p.mult for p in plans]).astype(np.float32 if dtype == torch.float32 else np.float64)
        self.bout_cpu = np.stack([p.bout for p in plans])
        self.st = int(_sensor(tuning, plans[0].sim_seed).sample_time)
        sp = _sensor(tuning, plans[0].sim_seed)._params      # the sensor's own clip, before the generator's 40-400
        self.smin, self.smax = float(sp["min"]), float(sp["max"])

    @torch.no_grad()
    def run(self) -> dict:
        tun, B, T = self.tuning, self.meals.size(0), self.days * DAY
        n = T // STEP
        z = lambda: torch.zeros(B, n, dtype=self.dt, device=self.dev)  # noqa: E731
        cgm_out, gsub_out, ins_out, carb_out, log_out = z(), z(), z(), z(), z()
        g0 = self.pts.gsub()
        hist = torch.stack([g0] * 4, 1)
        hlen = 1
        rate = self.sched[:, 0].clone()
        last_corr = torch.full((B,), -10_000, device=self.dev); last_res = last_corr.clone(); last_auto = last_corr.clone()
        reading = torch.zeros(B, dtype=self.dt, device=self.dev)
        maxmul = float(tun.loop_max_basal_multiple)
        chunk = None
        for minute in range(T):
            step, day = minute // STEP, minute // DAY
            if minute % DAY == 0:
                chunk = (torch.as_tensor(self.mult_cpu[:, minute:minute + DAY], device=self.dev),
                         torch.as_tensor(self.bout_cpu[:, minute:minute + DAY], device=self.dev))
            target, sched = self.target[:, day], self.sched[:, day]
            if minute % self.st == 0:
                reading = torch.clamp(self.pts.gsub() + self.noise[:, minute // self.st], self.smin, self.smax)
            if minute % STEP == 0:
                gsub_out[:, step] = self.pts.gsub()
                cgm = torch.clamp(reading, up.CGM_MIN, up.CGM_MAX)
                hist = torch.cat([hist[:, 1:], cgm[:, None]], 1)
                hlen = min(hlen + 1, 4)
                slope = (hist[:, 3] - hist[:, 0]) / 15.0 if hlen >= 4 else torch.zeros_like(cgm)
                eventual = cgm + 30.0 * slope
                looped = torch.where(torch.minimum(cgm, eventual) < 75.0, torch.zeros_like(cgm),
                                     torch.minimum(torch.clamp(sched + (eventual - target) / self.cf / 30.0, min=0.0),
                                                   sched * maxmul))
                rate = torch.where(self.loop, looped, sched)
                corr = (cgm > self.thr) & (minute - last_corr > 180) & (self.u[:, step, 0] < 0.5)
                self.pend[:, minute] += torch.where(corr, torch.clamp(self.dose * (cgm - target) / self.cf, min=0.0),
                                                 torch.zeros_like(cgm))
                last_corr = torch.where(corr, minute, last_corr)
                if hlen >= 4:
                    ab = (self.auto > 0) & (slope > 0.3) & (eventual > 170.0) & (minute - last_auto >= 15)
                    # Floored at 0, as in the generator: with a target above 170 (illness raises it) a prediction
                    # between 170 and the target gave a negative bolus, which drove the subcutaneous insulin below
                    # zero, where simglucose freezes it: no insulin reached the body again.
                    amount = torch.clamp(self.auto * (eventual - target) / self.cf, min=0.0, max=0.6)
                    self.pend[:, minute] += torch.where(ab, amount, torch.zeros_like(cgm))
                    last_auto = torch.where(ab, minute, last_auto)
                res = (cgm < tun.rescue_below) & (minute - last_res > 45)
                self.meals[:, minute] += torch.where(res, tun.rescue_carb_grams, 0.0).to(self.dt)
                self.logged[:, minute] += torch.where(res & (self.u[:, step, 1] < 0.5), tun.rescue_carb_grams, 0.0).to(self.dt)
                last_res = torch.where(res, minute, last_res)
                cgm_out[:, step] = cgm
            mult, bout = chunk[0][:, minute % DAY], chunk[1][:, minute % DAY]
            self.pts.set_varying(mult)
            delivered = torch.where(bout, torch.zeros_like(rate), rate)
            insulin = delivered + self.pend[:, minute]
            self.pts.step(self.meals[:, minute], insulin)
            ins_out[:, step] += insulin
            carb_out[:, step] += self.meals[:, minute]
            log_out[:, step] += self.logged[:, minute]
        return {"cgm": cgm_out, "gsub": gsub_out, "ins": ins_out, "carb": carb_out, "logged": log_out}
