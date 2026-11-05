"""Equilibrium-anchored bodies, separately logged food, and causal treatment.

The physiological derivative is called from an explicit upstream py-mgipsim
checkout. No upstream equation implementation is vendored here. These policy
settings are research fixtures, never patient treatment recommendations.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from synthetic.py_mgipsim.capacity_probe import Patient
from synthetic.py_mgipsim.posterior import run

STEPS = 288
MGDL = 18.0182
MMOL_PER_GRAM = 1000.0 / 180.156


@dataclass(frozen=True)
class ClinicalProfile:
    source_id: str
    basal_uh: float
    logged_carbs_day: float
    actual_carbs_day: float
    logging_probability: float
    target_mgdl: float


def fit_profiles(calibration: list[pl.DataFrame]) -> tuple[list[ClinicalProfile], dict]:
    """Use only the first 14 days of calibration people, never audit people.

    Actual intake is not identified from sparse diaries. Below 60 logged g/day
    use the median of better-logged calibration profiles as a stated hypothesis.
    Zero logged meals do not imply a fasting person.
    """
    summaries, residuals = [], []
    for frame in calibration:
        f = frame.head(14 * STEPS)
        if f.height != 14 * STEPS:
            raise ValueError("Clinical calibration needs 14 complete five-minute days")
        # Fixed 24h blocks avoid counting two partial calendar dates as two days.
        daily = f["carbs"].fill_null(0).fill_nan(0).to_numpy().reshape(14, STEPS).sum(axis=1)
        logged = float(daily.mean())
        glucose = f["CGM"].to_numpy()
        target = float(np.clip(np.nanpercentile(glucose, 35), 100, 160))
        summaries.append((f["id"][0], float(f["basal"].median()) * 12, logged, target))
        if logged >= 60:
            z = np.log((daily + 10) / (logged + 10))
            residuals.append(z - z.mean())
    if not residuals:
        raise ValueError("No sufficiently logged calibration profiles")
    fallback = float(np.median([r[2] for r in summaries if r[2] >= 60]))
    pooled = np.concatenate(residuals)
    raw_phi = sum(float(z[:-1] @ z[1:]) for z in residuals) / max(
        sum(float(z[:-1] @ z[:-1]) for z in residuals), 1e-9)
    raw_sd = float(pooled.std(ddof=1))
    profiles = []
    for uid, basal, logged, target in summaries:
        if not np.isfinite(basal) or basal <= 0:
            raise ValueError(f"Invalid basal in calibration profile {uid}")
        actual = logged if logged >= 60 else fallback
        profiles.append(ClinicalProfile(uid, basal, logged, actual, min(logged / actual, 1.), target))
    return profiles, {"fitting_days": 14, "profiles": len(profiles),
        "incomplete_diary_hypothesis_threshold_g_day": 60., "fallback_actual_carbs_day": fallback,
        "profiles_using_fallback": sum(p.logged_carbs_day < 60 for p in profiles),
        "day_log_carb_raw_phi": raw_phi, "day_log_carb_phi": float(np.clip(raw_phi, 0, .8)),
        "day_log_carb_raw_sd": raw_sd, "day_log_carb_sd": float(np.clip(raw_sd, .1, .6)),
        "warning": "Food/logging decomposition and inferred policy targets are hypotheses, not identified clinical truth."}


def anchor_body(model_class, body: Patient, profile: ClinicalProfile, name: str) -> tuple[Patient, dict]:
    """Keep a body intact except for joint SI scaling consistent with its basal.

    At fixed fasting G=6 mmol/L, multiplying all kb gains by s and basal by
    1/s preserves insulin-action equilibria. Use the upstream equilibrium API.
    """
    native_mu_min = float(model_class.get_basal_equilibrium(body.parameters[None], np.array([6.]))[0])
    desired_mu_min = profile.basal_uh * 1000 / 60
    scale = native_mu_min / desired_mu_min
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("No positive finite basal equilibrium")
    parameters = body.parameters.copy()
    parameters[:3] *= scale
    patient = Patient(name, parameters, profile.basal_uh, body.carb_insulin_ratio * scale)
    return patient, {"body_template": body.name, "clinical_profile": profile.source_id,
        "si_scale": scale, "native_equilibrium_basal_uh": native_mu_min * 60 / 1000,
        "assigned_basal_uh": profile.basal_uh, "carb_ratio_g_u": patient.carb_insulin_ratio,
        "fasting_equilibrium_mgdl": 6 * MGDL,
        "si_scale_outside_0_2_to_5": bool(scale < .2 or scale > 5)}


def initial_states(rt, patients: list[Patient]) -> np.ndarray:
    m = rt.model(sampling_time=1)
    m.parameters = rt.parameters(np.stack([p.parameters for p in patients]))
    u = np.zeros((len(patients), 5, 1))
    for i, p in enumerate(patients):
        u[i, 2] = p.parameters[15]
        u[i, 3] = p.basal_units_per_hour * 1000 / 60
    signals = []
    for channel in range(5):
        s = rt.signal()
        s.sampled_signal = u[:, channel]
        signals.append(s)
    m.inputs = rt.inputs(*signals)
    m.preprocessing()
    return m.initial_conditions.as_array.copy()


def equilibrium_check(rt, patients) -> dict:
    state = initial_states(rt, patients)
    p = np.stack([b.parameters for b in patients])
    u = np.zeros((len(patients), 5))
    u[:, 2] = p[:, 15]
    u[:, 3] = np.array([b.basal_units_per_hour * 1000 / 60 for b in patients])
    residual = np.max(np.abs(rt.model.model(state.copy(), 0., p, u)), axis=1)
    return {"max_absolute_state_derivative": float(residual.max()),
            "per_person_residual": residual, "passed": bool(np.all(residual < 1e-8))}


def insulin_response(rt, patients) -> tuple[np.ndarray, dict]:
    """Quarter-unit challenge at rest; response magnitude sets a policy scale."""
    n = len(patients)
    u = np.zeros((n, 5, 1440))
    for i, p in enumerate(patients):
        u[i, 2] = p.parameters[15]
        u[i, 3] = p.basal_units_per_hour * 1000 / 60
    fasting, r0, i0 = run(rt, patients, u, np.zeros((n, 1, 2)))
    u[:, 3, 360] += 250.
    pulse, r1, i1 = run(rt, patients, u, np.zeros((n, 1, 2)))
    nadir = np.min(pulse[:, 72:] - fasting[:, 72:], axis=1)
    raw = -nadir / .25
    # A numerical controller guardrail, not a fitted clinical insulin factor.
    effect = np.clip(raw, 10, 150)
    return effect, {"pulse_u": .25, "glucose_drop_per_u": raw,
        "policy_scale_guardrail_g_u": [10, 150], "guardrail_count": int(np.sum(raw != effect)),
        "numerically_valid": int(np.sum((r0 <= .001) & (r1 <= .001) & (i0 == 0) & (i1 == 0))),
        "insulin_direction_pass": int(np.sum(nadir < -1)), "people": n}


def calendar(profiles, patients, days, seed, day_fit):
    """Generate actual food, separately logged meals and planned meal doses."""
    rng = np.random.default_rng(seed)
    n = len(patients)
    actual, logged, doses = (np.zeros((n, days * STEPS)) for _ in range(3))
    phi, sd = day_fit["day_log_carb_phi"], day_fit["day_log_carb_sd"]
    for i, (profile, patient) in enumerate(zip(profiles, patients, strict=True)):
        z = rng.normal(0, sd)
        for day in range(days):
            if day:
                z = phi * z + rng.normal(0, sd * np.sqrt(1 - phi**2))
            multiplier = np.exp(np.clip(z, -np.log(2), np.log(2)) - .5 * sd**2)
            shares = rng.dirichlet([4., 5., 6.])
            for hour, share in zip([7.5, 12.5, 18.5], shares, strict=True):
                step = day * STEPS + int(np.clip(round((hour * 60 + rng.normal(0, 40)) / 5), 12, 270))
                grams = profile.actual_carbs_day * multiplier * share
                actual[i, step] += grams
                if rng.random() < profile.logging_probability:
                    logged[i, step] += grams
                if rng.random() >= .12:
                    delay = int(np.clip(round(rng.normal(5, 15) / 5), 0, 12))
                    dose = .85 * grams / patient.carb_insulin_ratio * rng.lognormal(-.5 * .15**2, .15)
                    doses[i, min(step + delay, doses.shape[1] - 1)] += dose
    # Spread ingested slow carbohydrate over 15 minutes, conserving mass.
    slow_rate = actual.copy()
    slow_rate[:, 1:] += actual[:, :-1]
    slow_rate[:, 2:] += actual[:, :-2]
    slow_rate *= MMOL_PER_GRAM / 15
    return slow_rate, logged, doses, actual


def sensor_error(n, steps, seed, sd=5., phi=.85):
    rng = np.random.default_rng(seed)
    out = np.empty((n, steps))
    out[:, 0] = rng.normal(0, sd, n)
    for k in range(1, steps):
        out[:, k] = phi * out[:, k - 1] + rng.normal(0, sd * np.sqrt(1 - phi**2), n)
    return out


def make_integrator(derivative):
    from numba import njit

    @njit
    def integrate(initial, parameters, slow_rate, logged_meals, meal_doses, noise,
                  basal_uh, isf, targets, feedback, dt=1., rescue_enabled=True):
        n, steps = slow_rate.shape
        state = initial.copy()
        observed = np.empty((n, steps))
        clean = np.empty((n, steps))
        basal = np.empty((n, steps))
        bolus = np.zeros((n, steps))
        carbs = logged_meals.copy()
        repairs, invalid, clipped, rescue_count = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        iob, last_glucose = np.zeros(n), np.full(n, 6 * MGDL)
        last_rescue = np.full(n, -100)
        substeps = int(round(1 / dt))
        u = np.zeros((n, 5))
        for k in range(steps):
            rate, extra, rescue = basal_uh.copy(), np.zeros(n), np.zeros(n)
            for i in range(n):
                clean[i, k] = state[i, 8] * MGDL
                raw = clean[i, k] + noise[i, k]
                clipped[i] += raw < 40 or raw > 400
                g = min(400., max(40., raw))
                observed[i, k] = g
                # Only current/past observations and previously delivered doses.
                iob[i] *= np.exp(-5 / 180.)
                trend = min(2., max(-2., (g - last_glucose[i]) / 5))
                predicted = g + 15 * trend
                if feedback:
                    correction = .35 * (predicted - targets[i]) / isf[i] / 2
                    correction -= .10 * iob[i] / 3
                    rate[i] = min(2 * basal_uh[i], max(0., basal_uh[i] + correction))
                    if g < 85 or predicted < 75:
                        rate[i] = 0.
                    # Extra delivery is a real controller pulse, not ledger relabeling.
                    if rate[i] > basal_uh[i]:
                        extra[i] = (rate[i] - basal_uh[i]) / 12
                        rate[i] = basal_uh[i]
                if rescue_enabled and g < 70 and k - last_rescue[i] >= 4:
                    rescue[i] = 12.
                    carbs[i, k] += 12.
                    rescue_count[i] += 1
                    last_rescue[i] = k
                basal[i, k] = rate[i] / 12
                bolus[i, k] = meal_doses[i, k] + extra[i]
                iob[i] += bolus[i, k]
                last_glucose[i] = g
            for minute in range(5):
                u[:, 0] = rescue * MMOL_PER_GRAM / 5
                u[:, 1] = slow_rate[:, k]
                u[:, 2] = parameters[:, 15]
                u[:, 3] = rate * 1000 / 60
                if minute == 0:
                    u[:, 3] += bolus[:, k] * 1000
                for sub in range(substeps):
                    t = k * 5. + minute + sub * dt
                    repairs += (state[:, 6] < parameters[:, 17]) | (state[:, 6] > 32 * parameters[:, 17])
                    a = derivative(state.copy(), t, parameters, u)
                    s = state + .5 * dt * a
                    repairs += (s[:, 6] < parameters[:, 17]) | (s[:, 6] > 32 * parameters[:, 17])
                    b = derivative(s, t + .5 * dt, parameters, u)
                    s = state + .5 * dt * b
                    repairs += (s[:, 6] < parameters[:, 17]) | (s[:, 6] > 32 * parameters[:, 17])
                    c = derivative(s, t + .5 * dt, parameters, u)
                    s = state + dt * c
                    repairs += (s[:, 6] < parameters[:, 17]) | (s[:, 6] > 32 * parameters[:, 17])
                    d = derivative(s, t + dt, parameters, u)
                    state += dt * (a + 2*b + 2*c + d) / 6
                    for i in range(n):
                        if not np.all(np.isfinite(state[i])) or np.min(state[i]) < -1e-7:
                            invalid[i] += 1
        return (observed, clean, basal, bolus, carbs, repairs / (steps * 5 * substeps * 4),
                invalid / (steps * 5 * substeps), clipped / steps, rescue_count)

    return integrate
