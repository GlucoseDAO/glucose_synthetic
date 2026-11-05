"""Second composition: constrained response axes and empirical treatment budgets.

Uses the upstream physiological derivative; no added organs or daily parameter
drift. Policy formulas are simulator research fixtures, not treatment advice.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import polars as pl
from scipy.special import ndtr

from synthetic.hovorka_hybrid.model import MGDL, MMOL_PER_GRAM, STEPS, initial_states
from synthetic.py_mgipsim.capacity_probe import Patient

MISSED_PROBABILITY = .12


@dataclass(frozen=True)
class TreatmentProfile:
    source_id: str
    bolus_day: float
    boluses_day: float
    meal_fraction: float
    carb_ratio: float
    correction_gap_steps: int
    max_correction_u: float
    quantum_u: float = .05


def fit_treatment(calibration, profiles):
    """Descriptive association, not attribution of each observed dose's purpose."""
    measured, fractions = [], []
    for frame, profile in zip(calibration, profiles, strict=True):
        f = frame.head(14 * STEPS)
        dose = f["bolus"].fill_null(0).fill_nan(0).to_numpy()
        food = f["carbs"].fill_null(0).fill_nan(0).to_numpy()
        associated = np.zeros(len(food), dtype=bool)
        events = np.flatnonzero(food >= 15)
        for k in events:
            associated[max(0, k-3):min(len(food), k+11)] = True
        total = float(dose.sum())
        fraction = float(dose[associated].sum() / total) if total > 0 else np.nan
        usable = profile.logged_carbs_day >= 60 and len(events) >= 10 and total > 0
        if usable:
            fractions.append(float(np.clip(fraction, .4, .9)))
        positive = dose[dose > 0]
        measured.append({"bolus_day": total / 14, "boluses_day": len(positive) / 14,
            "association_fraction": fraction, "association_usable": usable,
            "positive_dose_p90": float(np.percentile(positive, 90)) if len(positive) else 0.})
    fallback = float(np.median(fractions)) if fractions else .7
    policies, diagnostics = [], []
    for row, p in zip(measured, profiles, strict=True):
        fraction = float(np.clip(row["association_fraction"], .4, .9)) if row["association_usable"] else fallback
        if row["bolus_day"] <= 0:
            raise ValueError(f"Cannot fit treatment budget without bolus data: {p.source_id}")
        raw_ratio = p.actual_carbs_day * (1 - MISSED_PROBABILITY) / (row["bolus_day"] * fraction)
        ratio = float(np.clip(raw_ratio, 2, 80))
        desired_corrections = max(row["boluses_day"] - 3 * (1 - MISSED_PROBABILITY), .5)
        gap = int(np.clip(round(STEPS / (3 * desired_corrections)), 3, 24))
        maximum = float(np.clip(row["positive_dose_p90"] / 2, .1, 2.5))
        policies.append(TreatmentProfile(p.source_id, row["bolus_day"], row["boluses_day"], fraction,
                                          ratio, gap, maximum))
        diagnostics.append({"source_id": p.source_id, **row, "meal_fraction_used": fraction,
            "raw_carb_ratio": raw_ratio, "carb_ratio_guardrail_used": bool(raw_ratio != ratio)})
    return policies, {"fitting_days": 14, "fallback_meal_association_fraction": fallback,
        "association_window_minutes": [-15, 50], "association_eligible_profiles": len(fractions),
        "profiles": diagnostics,
        "warning": "Dose/meal association and sparse-food imputation do not identify true meal doses or clinical settings."}


def clipped_log_normalizer(sd, bound=math.log(2)):
    """Exact stationary E[exp(clip(N(0, sd^2), -bound, bound))]."""
    if sd <= 0:
        return 1.
    low, high = ndtr(-bound / sd), ndtr(bound / sd)
    middle = math.exp(.5 * sd**2) * (ndtr((bound - sd**2) / sd) - ndtr((-bound - sd**2) / sd))
    return float(math.exp(-bound) * low + middle + math.exp(bound) * (1 - high))


def calendar_v2(profiles, policies, days, seed, day_fit):
    """Fixed random draws per event; different bodies share exactly the same inputs."""
    rng = np.random.default_rng(seed)
    n = len(profiles)
    actual, logged, doses = (np.zeros((n, days * STEPS)) for _ in range(3))
    phi, sd = day_fit["day_log_carb_phi"], day_fit["day_log_carb_sd"]
    norm = clipped_log_normalizer(sd)
    for i, (p, policy) in enumerate(zip(profiles, policies, strict=True)):
        z = rng.normal(0, sd)
        for day in range(days):
            if day:
                z = phi * z + rng.normal(0, sd * np.sqrt(1 - phi**2))
            total = p.actual_carbs_day * np.exp(np.clip(z, -np.log(2), np.log(2))) / norm
            shares = rng.dirichlet([4., 5., 6.])
            for hour, share in zip([7.5, 12.5, 18.5], shares, strict=True):
                k = day * STEPS + int(np.clip(round((hour*60 + rng.normal(0, 40)) / 5), 12, 270))
                grams = total * share
                actual[i, k] += grams
                if rng.random() < p.logging_probability:
                    logged[i, k] += grams
                if rng.random() >= MISSED_PROBABILITY:
                    delay = int(np.clip(round(rng.normal(5, 15) / 5), 0, 12))
                    dose = grams / policy.carb_ratio * rng.lognormal(-.5 * .15**2, .15)
                    dose = round(dose / policy.quantum_u) * policy.quantum_u
                    doses[i, min(k + delay, doses.shape[1]-1)] += dose
    slow = actual.copy()
    slow[:, 1:] += actual[:, :-1]
    slow[:, 2:] += actual[:, :-2]
    slow *= MMOL_PER_GRAM / 15
    return slow, logged, doses, actual


def constrain_response(rt, anchored: Patient, axes, name=None):
    """Change peripheral/action/meal response, solving EGP through the upstream API.

    Hepatic insulin gain and basal are fixed. At G=6, upstream glucose flux is
    affine in EGP0 with positive slope. Solve it rather than moving basal or CGM.
    """
    peripheral, insulin_time, meal_time = axes
    p = anchored.parameters.copy()
    p[:2] *= peripheral
    p[7] *= insulin_time
    p[[8, 34]] *= meal_time
    provisional = Patient(name or anchored.name, p, anchored.basal_units_per_hour, anchored.carb_insulin_ratio)
    state = initial_states(rt, [provisional])
    u = np.zeros((1, 5))
    u[0, 2], u[0, 3] = p[15], anchored.basal_units_per_hour * 1000 / 60
    p0, p1 = p.copy(), p.copy()
    p0[3], p1[3] = 0., 1.
    d0 = float(rt.model.model(state.copy(), 0., p0[None], u)[0, 6])
    d1 = float(rt.model.model(state.copy(), 0., p1[None], u)[0, 6])
    slope = d1 - d0
    if not np.isfinite(slope) or slope <= 1e-8:
        raise ValueError("Hepatic production not identifiable from this fasting constraint")
    egp = -d0 / slope
    ratio = egp / anchored.parameters[3]
    if not np.isfinite(egp) or egp <= 0 or not .2 <= ratio <= 5:
        raise ValueError(f"EGP production outside exploratory relative guardrail: {ratio}")
    p[3] = egp
    patient = Patient(name or anchored.name, p, anchored.basal_units_per_hour, anchored.carb_insulin_ratio)
    residual = float(np.max(np.abs(rt.model.model(initial_states(rt, [patient]), 0., p[None], u))))
    if residual > 1e-8:
        raise ValueError(f"Fasting constraint failed: {residual}")
    return patient, {"peripheral_scale": peripheral, "insulin_time_scale": insulin_time,
        "meal_time_scale": meal_time, "egp0_ratio_to_anchor": ratio, "equilibrium_residual": residual}


def policy_array(policies):
    return np.array([[p.carb_ratio, p.correction_gap_steps, p.max_correction_u, p.quantum_u] for p in policies])


def make_integrator_v2(derivative, track_daily=False):
    from numba import njit

    @njit
    def integrate(initial, parameters, slow_rate, logged, planned_doses, actual, noise,
                  basal_uh, isf, targets, policy, feedback=True, dt=1., rescue_enabled=True):
        n, steps = slow_rate.shape
        state = initial.copy()
        observed, clean, basal = np.empty((n, steps)), np.empty((n, steps)), np.empty((n, steps))
        bolus, carbs = np.zeros((n, steps)), logged.copy()
        repair, invalid, clipped, rescues = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        daily = np.zeros((4, n, (steps+287)//288)) if track_daily else np.zeros((4, n, 0))
        before = np.zeros((4, n))
        meal_iob, correction_iob, cob = np.zeros(n), np.zeros(n), np.zeros(n)
        last_correction, last_rescue = np.full(n, -100), np.full(n, -100)
        last_glucose = np.full(n, 6 * MGDL)
        u = np.zeros((n, 5))
        substeps = int(round(1 / dt))
        for k in range(steps):
            if track_daily and k%288==0:
                before[0], before[1], before[2], before[3] = repair.copy(), invalid.copy(), clipped.copy(), rescues.copy()
            rate, correction, rescue = basal_uh.copy(), np.zeros(n), np.zeros(n)
            for i in range(n):
                clean[i, k] = state[i, 8] * MGDL
                raw = clean[i, k] + noise[i, k]
                clipped[i] += raw < 40 or raw > 400
                g = min(400., max(40., raw))
                observed[i, k] = g
                tau = max(120., 2 * parameters[i, 7])
                meal_iob[i] *= np.exp(-5 / tau)
                correction_iob[i] *= np.exp(-5 / tau)
                cob[i] *= np.exp(-5 / max(30., 2 * parameters[i, 8]))
                cob[i] += actual[i, k]  # current known consumption, never future food
                meal_iob[i] += planned_doses[i, k]
                trend = min(2., max(-2., (g - last_glucose[i]) / 5))
                predicted = g + 15 * trend
                if feedback:
                    if g < 75 or predicted < 65:
                        rate[i] = 0.
                    if g > 180 and predicted > targets[i] + 30 and k-last_correction[i] >= policy[i, 1]:
                        net_iob = correction_iob[i] + max(0., meal_iob[i] - cob[i] / policy[i, 0])
                        needed = max(0., (predicted - targets[i]) / isf[i] - net_iob)
                        value = min(policy[i, 2], .6 * needed)
                        quantum = policy[i, 3]
                        value = np.floor(value / quantum) * quantum
                        if value >= quantum:
                            correction[i] = value
                            correction_iob[i] += value
                            last_correction[i] = k
                if rescue_enabled and g < 70 and k-last_rescue[i] >= 4:
                    rescue[i] = 12.
                    carbs[i, k] += 12.
                    rescues[i] += 1
                    last_rescue[i] = k
                basal[i, k] = rate[i] / 12
                bolus[i, k] = planned_doses[i, k] + correction[i]
                last_glucose[i] = g
            for minute in range(5):
                u[:, 0] = rescue * MMOL_PER_GRAM / 5
                u[:, 1] = slow_rate[:, k]
                u[:, 2] = parameters[:, 15]
                u[:, 3] = rate * 1000 / 60
                if minute == 0:
                    u[:, 3] += bolus[:, k] * 1000
                for sub in range(substeps):
                    t = k*5. + minute + sub*dt
                    repair += (state[:, 6] < parameters[:, 17]) | (state[:, 6] > 32*parameters[:, 17])
                    a = derivative(state.copy(), t, parameters, u)
                    s = state + .5*dt*a
                    repair += (s[:, 6] < parameters[:, 17]) | (s[:, 6] > 32*parameters[:, 17])
                    b = derivative(s, t+.5*dt, parameters, u)
                    s = state + .5*dt*b
                    repair += (s[:, 6] < parameters[:, 17]) | (s[:, 6] > 32*parameters[:, 17])
                    c = derivative(s, t+.5*dt, parameters, u)
                    s = state + dt*c
                    repair += (s[:, 6] < parameters[:, 17]) | (s[:, 6] > 32*parameters[:, 17])
                    d = derivative(s, t+dt, parameters, u)
                    state += dt*(a+2*b+2*c+d)/6
                    for i in range(n):
                        if not np.all(np.isfinite(state[i])) or np.min(state[i]) < -1e-7:
                            invalid[i] += 1
            if track_daily and (k%288==287 or k==steps-1):
                daily[0,:,k//288] = repair-before[0]
                daily[1,:,k//288] = invalid-before[1]
                daily[2,:,k//288] = clipped-before[2]
                daily[3,:,k//288] = rescues-before[3]
        if track_daily:
            return (observed, clean, basal, bolus, carbs, repair/(steps*5*substeps*4),
                    invalid/(steps*5*substeps), clipped/steps, rescues, daily)
        return (observed, clean, basal, bolus, carbs, repair/(steps*5*substeps*4),
                invalid/(steps*5*substeps), clipped/steps, rescues)

    return integrate
