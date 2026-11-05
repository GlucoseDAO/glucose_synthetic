"""Transparent food, perception and recording processes for the Hovorka core.

Only calibration records enter fitting. A recording-scale hypothesis never
changes the real file and must not be interpreted as a confirmed unit repair.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import polars as pl
from scipy.signal import lfilter

from synthetic.hovorka_hybrid.calibrated import clipped_log_normalizer, make_integrator_v2, policy_array
from synthetic.hovorka_hybrid.model import MMOL_PER_GRAM, STEPS, initial_states, insulin_response


def episodes(frame):
    f = frame.head(14*STEPS).sort("date")
    food = f["carbs"].fill_null(0).fill_nan(0).to_numpy()
    glucose = f["CGM"].to_numpy()
    times = f["date"].to_numpy().astype("datetime64[m]").astype(np.int64)
    events = np.flatnonzero(food>0)
    groups = []
    for k in events:
        if groups and k-groups[-1][-1]<=6:
            groups[-1].append(k)
        else:
            groups.append([k])
    out = []
    for indices in groups:
        k, grams = indices[0], float(food[indices].sum())
        # Definite small low-glucose food is left to the separate rescue process.
        if np.isfinite(glucose[k]) and glucose[k]<80 and grams<=25:
            continue
        out.append({"step": int(k), "day": int(times[k]//1440),
                    "hour": float(times[k]%1440/60), "amount": grams})
    daily = {}
    day_number = times//1440
    for d in np.unique(day_number):
        if np.sum(day_number==d)>=250:
            daily[int(d)] = sum(e["day"]==d for e in out)
    return out, daily


def fit_life(calibration, profiles, policies):
    if any(f.height<14*STEPS for f in calibration):
        raise ValueError("Need 14 complete calibration days")
    data = [episodes(f) for f in calibration]
    donors = [i for i,p in enumerate(profiles) if p.logged_carbs_day>=60]
    if len(donors)<3:
        raise ValueError("Too few better-logged profiles for a transparent food prior")
    tdd = np.array([float((f.head(14*STEPS)["basal"].fill_null(0).sum()
                         +f.head(14*STEPS)["bolus"].fill_null(0).sum())/14) for f in calibration])
    x = np.log(tdd[donors])
    y = np.log([profiles[i].logged_carbs_day for i in donors])
    slope, intercept = np.polyfit(x,y,1)
    residual_sd = float(max(.15, np.std(y-(slope*x+intercept), ddof=2)))
    donor_counts = [v for i in donors for v in data[i][1].values() if v>0]
    count_prior = np.bincount(np.clip(donor_counts,1,8), minlength=9)[1:].astype(float)+.5
    count_prior /= count_prior.sum()
    all_events = [e for i in donors for e in data[i][0]]
    hours = np.histogram([e["hour"] for e in all_events], bins=np.arange(25))[0].astype(float)+.5
    hours /= hours.sum()
    pooled_sd = float(np.clip(np.std(np.log([e["amount"] for e in all_events]), ddof=1), .2, 1.))
    patterns, hypotheses = [], []
    for j, (p, (events, daily)) in enumerate(zip(profiles, data, strict=True)):
        reliable_timing = len(events)>=20 and sum(v>0 for v in daily.values())>=8
        local_hours = np.histogram([e["hour"] for e in events], bins=np.arange(25))[0].astype(float)
        local_counts = np.bincount(np.clip(np.asarray([v for v in daily.values() if v>0],dtype=int),1,8), minlength=9)[1:].astype(float)
        if reliable_timing:
            hp = (local_hours+20*hours)/(local_hours.sum()+20)
            cp = (local_counts+4*count_prior)/(local_counts.sum()+4)
            sd = float(np.clip(np.std(np.log([e["amount"] for e in events]), ddof=1), .2, 1.))
        else:
            hp, cp, sd = hours.copy(), count_prior.copy(), pooled_sd
        patterns.append({"hour_probabilities": hp.tolist(), "count_probabilities": cp.tolist(),
            "mark_log_sd": sd, "uses_local_timing": reliable_timing,
            "observed_episodes": len(events), "complete_calendar_days": len(daily)})
        predicted = float(np.exp(intercept+slope*np.clip(np.log(tdd[j]), x.min(), x.max())))
        if p.logged_carbs_day>=60:
            cases = [(p.actual_carbs_day,1.,"logged_budget")]
        else:
            cases = [(p.actual_carbs_day,1.,"previous_imputation"),
                     (predicted,1.,"dose_conditioned_prior"),
                     (predicted*np.exp(residual_sd),1.,"upper_food_prior")]
            positive = calibration[j].head(14*STEPS)["carbs"].fill_null(0).to_numpy()
            positive = positive[positive>0]
            if len(positive)>=28 and np.max(positive)<15 and np.median(positive)<=10:
                cases.append((p.logged_carbs_day*15,15.,"exchange_scale_hypothesis"))
        unique = []
        for actual, scale, label in cases:
            actual = float(np.clip(actual, min(p.actual_carbs_day,95.), max(390.,p.actual_carbs_day)))
            actual = max(actual, p.logged_carbs_day*scale)
            if not any(abs(actual-c["actual_carbs_day"])<1 and scale==c["record_unit_scale"] for c in unique):
                unique.append({"actual_carbs_day":actual, "record_unit_scale":scale,"label":label,
                    "prior_penalty": .05*((np.log(actual)-np.log(predicted))/residual_sd)**2
                    if p.logged_carbs_day<60 else 0.})
        hypotheses.append(unique)
    return {"patterns":patterns,"food_hypotheses":hypotheses,
        "prior": {"log_food_intercept":float(intercept),"log_tdd_slope":float(slope),
            "log_residual_sd":residual_sd,"donor_profiles":donors,
            "tdd_log_support":[float(x.min()),float(x.max())],"count_prior":count_prior.tolist()},
        "fitting_days":14,"perception_log_sd":.15,
        "warning":"Food prior and recording scale are hypotheses; diet, recording units and selective logging are not separately identified"}


def adjusted(profile, policy, hypothesis):
    actual, scale = hypothesis["actual_carbs_day"], hypothesis["record_unit_scale"]
    p = replace(profile, actual_carbs_day=actual,
                logging_probability=min(profile.logged_carbs_day*scale/actual,1.))
    ratio = float(np.clip(actual*.88/(policy.bolus_day*policy.meal_fraction),2,80))
    return p, replace(policy,carb_ratio=ratio)


def calendar_life(profile, policy, pattern, days, seed, day_fit, unit_scale=1.):
    rng = np.random.default_rng(seed)
    actual, reported, doses, perceived = (np.zeros(days*STEPS) for _ in range(4))
    phi, sd = day_fit["day_log_carb_phi"],day_fit["day_log_carb_sd"]
    z = rng.normal(0,sd)
    normalizer = clipped_log_normalizer(sd)
    for day in range(days):
        if day:
            z = phi*z+rng.normal(0,sd*np.sqrt(1-phi**2))
        total = profile.actual_carbs_day*np.exp(np.clip(z,-np.log(2),np.log(2)))/normalizer
        count = int(rng.choice(np.arange(1,9),p=pattern["count_probabilities"]))
        times = []
        for _ in range(count):
            for attempt in range(32):
                hour = int(rng.choice(24,p=pattern["hour_probabilities"]))
                step = min(285,int((hour*60+rng.uniform(0,60))//5))
                if all(min(abs(step-t),288-abs(step-t))>=6 for t in times):
                    break
            else:
                possible = [k for k in range(286) if all(min(abs(k-t),288-abs(k-t))>=6 for t in times)]
                step = int(rng.choice(possible))
            times.append(step)
        times.sort()
        weights = rng.lognormal(0,pattern["mark_log_sd"],count)
        weights /= weights.sum()
        for step,share in zip(times,weights,strict=True):
            k = day*STEPS+step
            grams = total*share
            seen = grams*rng.lognormal(-.5*.15**2,.15)
            log_draw, miss_draw = rng.random(2)
            delay = int(np.clip(round(rng.normal(5,15)/5),0,12))
            actual[k] += grams
            perceived[k] += seen
            if log_draw<profile.logging_probability:
                reported[k] += seen/unit_scale
            if miss_draw>=.12:
                dose = round(seen/policy.carb_ratio/policy.quantum_u)*policy.quantum_u
                if k+delay<len(doses):
                    doses[k+delay] += dose
    rate = actual.copy()
    rate[1:] += actual[:-1]
    rate[2:] += actual[:-2]
    rate *= MMOL_PER_GRAM/15
    return rate,reported,doses,perceived,actual


def bank_life(profiles,policies,patterns,pairs,days,seed,day_fit,scales):
    rows = [[] for _ in range(6)]
    cache = {}
    for p,policy,pattern,(j,b),scale in zip(profiles,policies,patterns,pairs,scales,strict=True):
        key=(j,b,p.actual_carbs_day,p.logging_probability,policy.carb_ratio,scale)
        if key in cache:
            values,noise=cache[key]
            for dest,v in zip(rows[:5],values,strict=True):dest.append(v)
            rows[5].append(noise)
            continue
        a,bseed = np.random.SeedSequence([seed,j,b]).generate_state(2)
        values = calendar_life(p,policy,pattern,days,int(a),day_fit,scale)
        for dest,v in zip(rows[:5],values,strict=True):
            dest.append(v)
        rng = np.random.default_rng(int(bseed))
        innovations = rng.normal(0,5*np.sqrt(1-.85**2),days*STEPS)
        innovations[0] /= np.sqrt(1-.85**2)
        noise=lfilter([1.],[1.,-.85],innovations)
        rows[5].append(noise)
        cache[key]=(values,noise)
    return tuple(np.stack(r) for r in rows)


def life_engines(derivative):
    from numba import njit
    @njit
    def mixed(state,t,parameters,forcing):
        u = forcing.copy()
        u[:,0] += .4*forcing[:,1]
        u[:,1] *= .6
        return derivative(state,t,parameters,u)
    return {0.:make_integrator_v2(derivative),.4:make_integrator_v2(mixed)},mixed


def execute_life(rt,engines,patients,profiles,policies,mixes,scales,bank):
    rate,reported,doses,perceived,actual,noise = bank
    n,steps = rate.shape
    combined = [np.empty((n,steps)) for _ in range(5)]+[np.empty(n) for _ in range(4)]
    effect,challenge = insulin_response(rt,patients)
    initial = initial_states(rt,patients)
    parameters = np.stack([p.parameters for p in patients])
    for mix in (0.,.4):
        idx = np.flatnonzero(np.asarray(mixes)==mix)
        if not len(idx):
            continue
        out = engines[mix](initial[idx],parameters[idx],rate[idx],reported[idx],doses[idx],perceived[idx],noise[idx],
            np.array([patients[i].basal_units_per_hour for i in idx]),effect[idx],
            np.array([profiles[i].target_mgdl for i in idx]),policy_array([policies[i] for i in idx]))
        for dest,value in zip(combined,out,strict=True):
            dest[idx] = value
    # Rescue physiology is in grams; the output honors the same hypothesized recording units.
    combined[4] = reported+(combined[4]-reported)/np.asarray(scales)[:,None]
    return tuple(combined),challenge
