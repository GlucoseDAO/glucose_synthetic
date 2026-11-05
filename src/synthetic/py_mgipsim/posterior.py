"""Likelihood-free joint-population pilot, using an explicit py-mgipsim checkout.

This is a finite importance-sampling approximation, not Cambridge MCMC e-cloning.
No upstream source is copied. Four log multipliers are inferred together, keeping
the bundled joint bodies intact. Sensor/policy and daily drift remain experimental.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import timedelta
import json
import math
from pathlib import Path
import time

import numpy as np
import polars as pl
from scipy.special import logsumexp
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from synthetic.py_mgipsim.capacity_probe import (
    Patient, add_upstream_to_path, load_patients, simulate, upstream_commit,
)
from synthetic.py_mgipsim.free_living_probe import calendar_separation, duplicate_screen
from synthetic.realism import KEY_METRICS, compare, person_metrics, render_markdown
from synthetic.uva_padova.long_stay_probe import day_frame, saturation, spread

AXES = ("insulin_sensitivity", "insulin_time", "meal_time", "endogenous_production")
PRIOR_SD = np.array([0.40, 0.25, 0.25, 0.20])
FIT_METRICS = ("mean_glucose", "cv", "tir_70_180", "tbr_70", "tar_250", "meal_rise")
# ABC observation/discrepancy scales, fixed before the audit is opened.
TOLERANCE = np.array([20., 8., 12., 4., 8., 20.])
STEPS = 288


def clean_json(value):
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean_json(value.tolist())
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def weights_from_distances(distances: np.ndarray) -> np.ndarray:
    logw = -0.5 * np.asarray(distances, dtype=float)
    if not np.isfinite(logw).any():
        raise ValueError("No valid importance particles for this calibration person")
    logw[~np.isfinite(logw)] = -np.inf
    return np.exp(logw - logsumexp(logw))


def transform_parameters(base: np.ndarray, log_axes: np.ndarray) -> np.ndarray:
    """Preserve body covariance; vary only four named, joint fitted axes."""
    p = base.copy()
    p[:3] *= np.exp(log_axes[0])
    p[7] *= np.exp(log_axes[1])
    p[8] *= np.exp(log_axes[2])
    p[34] *= np.exp(log_axes[2])
    p[3] *= np.exp(log_axes[3])
    return p


def daily_latents(days: int, seed: int, enabled: bool = True) -> np.ndarray:
    """Stationary correlated log SI/action-time deviations; assumed, not fitted."""
    if days < 1:
        raise ValueError("days must be positive")
    if not enabled:
        return np.zeros((days, 2))
    rng = np.random.default_rng(seed)
    sd = np.array([0.35, 0.25])
    cov = np.outer(sd, sd) * np.array([[1., .4], [.4, 1.]])
    phi = .70
    values = np.empty((days, 2))
    values[0] = rng.multivariate_normal(np.zeros(2), cov)
    for day in range(1, days):
        values[day] = phi * values[day - 1] + rng.multivariate_normal(
            np.zeros(2), cov * (1 - phi**2))
    return values


def read_people(path: Path, count: int, days: int, seed: int) -> tuple[list[pl.DataFrame], dict]:
    """Freeze source:id splits on dense calendar windows, preserving missing CGM."""
    lf = pl.scan_parquet(path).select("id", "source_file", "date", "CGM", "basal", "bolus", "carbs")
    lf = lf.with_columns(
        (pl.col("source_file").fill_null("unknown") + ":" + pl.col("id")).alias("id"))
    eligible = lf.group_by("id").agg(
        pl.col("date").filter(pl.col("CGM").is_finite()).min().alias("start"), pl.col("date").max().alias("end"),
        (pl.col("basal").fill_null(0) > 0).mean().alias("basal_fraction"),
        pl.col("carbs").fill_null(0).sum().alias("carbs"),
    ).filter((pl.col("end") - pl.col("start") >= pl.duration(days=days)) &
             (pl.col("basal_fraction") > .8) & (pl.col("carbs") > 0)).collect()
    ids = sorted(eligible["id"].to_list())
    print(f"{len(ids)} treatment-complete candidates; selecting {count} people x {days} days", flush=True)
    np.random.default_rng(seed).shuffle(ids)
    # Read candidates in small batches; source filtering limits memory on 132M rows.
    found = []
    for offset in range(0, len(ids), count * 2):
        selected = eligible.filter(pl.col("id").is_in(ids[offset:offset + count * 2])).select("id", "start")
        data = (lf.join(selected.lazy(), on="id")
                .filter((pl.col("date") >= pl.col("start")) &
                        (pl.col("date") < pl.col("start") + pl.duration(days=days + 14)))
                .collect().sort(["id", "date"]))
        parts = {p["id"][0]: p for p in data.partition_by("id", maintain_order=True)}
        for uid in ids[offset:offset + count * 2]:
            p = parts[uid].unique("date", keep="first", maintain_order=True)
            for shift in (0, 7, 14):
                start = p["date"][0] + timedelta(days=shift)
                grid = pl.DataFrame({"date": pl.datetime_range(start, start + timedelta(days=days),
                                                                 interval="5m", closed="left", eager=True)}).with_columns(pl.col("date").cast(p.schema["date"]))
                q = grid.join(p.drop("start"), on="date", how="left").with_columns(
                    pl.col("id").fill_null(uid), pl.col("source_file").forward_fill(),
                    pl.col("basal").fill_nan(None).forward_fill())
                seen = q["CGM"].is_finite().fill_null(False).to_numpy().reshape(days,STEPS)
                if seen.mean() < .8 or np.min(seen.sum(axis=1)) < 200:
                    continue
                found.append(q)
                break
            if len(found) == count:
                return found, {"eligible_people": len(ids), "selected_ids": [f["id"][0] for f in found],
                               "days_per_person": days, "identity": "source_file:id",
                               "quality":">=80% observed CGM overall, >=200/day; missing CGM retained, basal causally forward-filled"}
        print(f"screened {min(offset+count*2,len(ids))} people; retained {len(found)}", flush=True)
    raise ValueError(f"Only {len(found)} sufficiently complete people, need {count}")


def summaries(frame: pl.DataFrame) -> dict[str, float]:
    return person_metrics(frame["CGM"].to_numpy(), frame["basal"].fill_null(0).to_numpy() * 12,
                          frame["bolus"].fill_null(0).to_numpy(), frame["carbs"].fill_null(0).to_numpy())


@dataclass
class Runtime:
    model: object
    parameters: object
    inputs: object
    signal: object
    integrate: object


def runtime(upstream: Path) -> Runtime:
    add_upstream_to_path(upstream)
    from numba import njit
    from pymgipsim.InputGeneration.signal import Signal
    from pymgipsim.VirtualPatient.Models.T1DM.ExtHovorka.Inputs import Inputs
    from pymgipsim.VirtualPatient.Models.T1DM.ExtHovorka.Model import Model
    from pymgipsim.VirtualPatient.Models.T1DM.ExtHovorka.Parameters import Parameters
    derivative = Model.model

    @njit
    def integrate(initial, parameters, forcing, latents):
        state = initial.copy()
        minutes = forcing.shape[2]
        output = np.empty((len(state), minutes // 5))
        repairs = np.zeros(len(state))
        invalid = np.zeros(len(state))
        for minute in range(minutes):
            if minute % 5 == 0:
                output[:, minute // 5] = state[:, 8] * 18.0182
            p = parameters.copy()
            day = minute // 1440
            p[:, :3] *= np.exp(latents[:, day, 0:1])
            p[:, 7] *= np.exp(latents[:, day, 1])
            u = forcing[:, :, minute].copy()
            # Count the upstream Q1 hard repairs at every RK stage, before its
            # derivative mutates the state. No silent clipping in our wrapper.
            repairs += ((state[:, 6] < p[:, 17]) | (state[:, 6] > 32 * p[:, 17]))
            k1 = derivative(state.copy(), float(minute), p, u)
            s2 = state + .5 * k1
            repairs += ((s2[:, 6] < p[:, 17]) | (s2[:, 6] > 32 * p[:, 17]))
            k2 = derivative(s2, minute + .5, p, u)
            s3 = state + .5 * k2
            repairs += ((s3[:, 6] < p[:, 17]) | (s3[:, 6] > 32 * p[:, 17]))
            k3 = derivative(s3, minute + .5, p, u)
            s4 = state + k3
            repairs += ((s4[:, 6] < p[:, 17]) | (s4[:, 6] > 32 * p[:, 17]))
            k4 = derivative(s4, minute + 1., p, u)
            state += (k1 + 2*k2 + 2*k3 + k4) / 6.
            for person in range(len(state)):
                if not np.all(np.isfinite(state[person])) or np.min(state[person]) < -1e-7:
                    invalid[person] += 1
        return output, repairs / (4 * minutes), invalid / minutes
    return Runtime(Model, Parameters, Inputs, Signal, integrate)


def observed_forcing(frame: pl.DataFrame) -> np.ndarray:
    """Recorded bin totals delivered at bin start; no glucose used as input."""
    n = frame.height
    u = np.zeros((5, n * 5))
    u[2] = 65.
    u[3] = np.repeat(frame["basal"].fill_null(0).to_numpy() * 200., 5)
    u[3, ::5] += frame["bolus"].fill_null(0).to_numpy() * 1000.
    # Slow carbohydrate absorbed over each observed five-minute bin.
    u[1] = np.repeat(frame["carbs"].fill_null(0).to_numpy() * 1000. / 180.156 / 5., 5)
    return u


def run(rt: Runtime, patients: list[Patient], forcing: np.ndarray, latents: np.ndarray):
    model = rt.model(sampling_time=1)
    model.parameters = rt.parameters(np.stack([p.parameters for p in patients]))
    signals = []
    for channel in range(5):
        signal = rt.signal()
        signal.sampled_signal = forcing[:, channel, :]
        signals.append(signal)
    model.inputs = rt.inputs(*signals)
    model.preprocessing()
    return rt.integrate(model.initial_conditions.as_array, model.parameters.as_array, forcing, latents)


def verify_solver(rt, body):
    forcing = np.zeros((1,5,1440))
    forcing[:,2,:] = body.parameters[15]
    forcing[:,3,:] = body.basal_units_per_hour*1000/60
    forcing[:,1,360:375] = 40*1000/180.156/15
    forcing[:,3,345] += 2000
    expected = simulate([body],forcing,rt.model,rt.parameters,rt.inputs,rt.signal)[:,::5]
    actual,_,_ = run(rt,[body],forcing,np.zeros((1,1,2)))
    error = float(np.max(np.abs(expected-actual)))
    if not np.isfinite(error) or error > 1e-7:
        raise AssertionError(f"Compiled solver differs from existing RK4 reference: {error}")
    return {"matched_existing_RK4":True,"max_error_mgdl":error,"scenario":"one-day meal plus bolus, no drift"}


def sensor(clean: np.ndarray, seed: int) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    error = np.empty_like(clean)
    error[:, 0] = rng.normal(0., 7., len(clean))
    for step in range(1, clean.shape[1]):
        error[:, step] = .85 * error[:, step - 1] + rng.normal(0., 7. * math.sqrt(1-.85**2), len(clean))
    raw = clean + error
    return np.clip(raw, 40., 400.), float(np.mean((raw < 40.) | (raw > 400.)))


def frame_from_arrays(glucose, basal, bolus, carbs, uid):
    n = len(glucose)
    return pl.DataFrame({"id": [uid] * n,
        "date": (np.datetime64("2021-01-01", "us") + np.arange(n) * np.timedelta64(5, "m")),
        "CGM": glucose, "basal": basal, "bolus": bolus, "carbs": carbs,
        "source_file": ["SIM-Hovorka-ABC"] * n})


def fit(rt: Runtime, bodies: list[Patient], people: list[pl.DataFrame], particles: int, seed: int):
    rng = np.random.default_rng(seed)
    posterior, diagnostics = [], []
    for index, person in enumerate(people):
        # First week warms hidden compartments; second week supplies the likelihood.
        target = summaries(person.slice(7*STEPS, 7*STEPS))
        axes = rng.normal(size=(particles, 4)) * PRIOR_SD
        base_indices = rng.integers(len(bodies), size=particles)
        candidates = [Patient(f"fit_{index}_{i}", transform_parameters(bodies[j].parameters, x),
                              float(person["basal"].median())*12, bodies[j].carb_insulin_ratio)
                      for i, (j, x) in enumerate(zip(base_indices, axes))]
        forcing = np.repeat(observed_forcing(person.slice(0, 14*STEPS))[None], particles, axis=0)
        forcing[:, 2, :] = np.array([p.parameters[15] for p in candidates])[:, None]
        clean, repair, invalid = run(rt, candidates, forcing, np.zeros((particles, 14, 2)))
        observed, _ = sensor(clean, seed + index)
        distance = []
        for i in range(particles):
            pred = person.slice(7*STEPS, 7*STEPS).with_columns(pl.Series("CGM", observed[i, 7*STEPS:]))
            metrics = summaries(pred)
            z = np.array([(metrics[m]-target[m])/s for m, s in zip(FIT_METRICS, TOLERANCE)])
            valid = np.isfinite(z)
            d = float(np.mean(z[valid]**2) * len(FIT_METRICS)) if valid.sum() >= 4 else np.inf
            distance.append(d if repair[i] <= .001 and invalid[i] == 0 else np.inf)
        if not np.isfinite(distance).any():
            diagnostics.append({"person":person["id"][0],"ess":0.,"valid_particles":0,
                                "failure":"No particle passed the solver/repair and summary checks"})
            print(f"fit {index+1}/{len(people)}: NO VALID PARTICLES",flush=True)
            continue
        w = weights_from_distances(np.array(distance))
        for i in range(particles):
            posterior.append({"calibration_person": index, "body": int(base_indices[i]),
                              "log_axes": axes[i], "weight": w[i] / len(people)})
        diagnostics.append({"person": person["id"][0], "ess": 1./np.sum(w*w),
                            "valid_particles": int(np.isfinite(distance).sum()),
                            "best_distance_squared": float(np.min(distance)),
                            "max_weight": float(w.max())})
        print(f"fit {index+1}/{len(people)}: ESS={1/np.sum(w*w):.1f}/{particles}", flush=True)
    if not posterior:
        raise ValueError("No calibration person had a valid particle; population fitting failed")
    total = sum(p["weight"] for p in posterior)
    for item in posterior:
        item["weight"] /= total
    return posterior, diagnostics


def draw_population(posterior, bodies, people, count, seed):
    rng = np.random.default_rng(seed)
    weights = np.array([p["weight"] for p in posterior])
    picks = rng.choice(len(posterior), count, p=weights/weights.sum())
    patients, policies = [], []
    for k, pick in enumerate(picks):
        item = posterior[pick]
        body = bodies[item["body"]]
        person = people[item["calibration_person"]]
        basal = float(person["basal"].median()) * 12
        daily = person.with_columns(pl.col("date").dt.truncate("1d").alias("day")).group_by("day").agg(
            pl.col("carbs").sum(), pl.col("bolus").sum())
        # Daily mean preserves the observed event budget when many days have
        # no logged meals; a median of zero would erase every meal in a calendar.
        carb_day = float(daily["carbs"].mean())
        bolus_day = float(daily["bolus"].mean())
        # Correlated clinical policy attributes sampled with the physiological particle.
        ratio = carb_day / max(bolus_day, .1)
        patients.append(Patient(f"abc_{k:04}", transform_parameters(body.parameters, np.asarray(item["log_axes"])),
                                basal, ratio))
        policies.append({"carbs_day": carb_day, "carb_ratio": ratio})
    return patients, policies, picks


def challenges(rt, patients):
    """Matched noise-free fasting/meal/insulin tests, without fitting to their answers."""
    outputs, numerical = {}, {}
    for scenario in ("fasting", "meal", "insulin"):
        u = np.zeros((len(patients), 5, 1440))
        for i, p in enumerate(patients):
            u[i, 2] = p.parameters[15]
            u[i, 3] = p.basal_units_per_hour*1000./60.
        if scenario == "meal":
            u[:, 1, 360:375] = 40.*1000./180.156/15.
        if scenario == "insulin":
            u[:, 3, 360] += 1000.
        g, repair, invalid = run(rt, patients, u, np.zeros((len(patients),1,2)))
        outputs[scenario] = g
        numerical[scenario] = (repair <= .001) & (invalid == 0)
    meal_delta = outputs["meal"][:,72:] - outputs["fasting"][:,72:]
    insulin_delta = outputs["insulin"][:,72:] - outputs["fasting"][:,72:]
    meal_peak = np.max(meal_delta,axis=1)
    insulin_nadir = np.min(insulin_delta,axis=1)
    finite = np.ones(len(patients),dtype=bool)
    for valid in numerical.values():
        finite &= valid
    accepted = finite & (meal_peak > 5.) & (insulin_nadir < -2.)
    return {"candidates": len(patients), "accepted": int(accepted.sum()),
            "accepted_fraction": float(accepted.mean()), "numerically_valid": int(finite.sum()),
            "meal_direction_pass": int((meal_peak > 5.).sum()),
            "insulin_direction_pass": int((insulin_nadir < -2.).sum()),
            "required_fraction": .8, "passed": bool(accepted.mean() >= .8),
            "warning": "Exploratory matched sign/solver test, no clinical response or equivalence-class qualification."}


def held_week_check(rt, posterior, bodies, calibration, seed):
    """Later weeks from calibration people, carried forward without CGM assimilation."""
    rng = np.random.default_rng(seed)
    rows = []
    for index, person in enumerate(calibration):
        particles = [p for p in posterior if p["calibration_person"] == index]
        if not particles:
            rows.append({"person":person["id"][0],"failure":"No valid calibration particles"})
            continue
        weights = np.array([p["weight"] for p in particles])
        selected = rng.choice(len(particles), 8, p=weights/weights.sum())
        patients = []
        for pick in selected:
            item = particles[pick]
            body = bodies[item["body"]]
            patients.append(Patient("check", transform_parameters(body.parameters,np.asarray(item["log_axes"])),
                                    float(person["basal"].median())*12, body.carb_insulin_ratio))
        u = np.repeat(observed_forcing(person.slice(0,28*STEPS))[None],len(patients),axis=0)
        u[:,2,:] = np.array([p.parameters[15] for p in patients])[:,None]
        glucose, repair, invalid = run(rt,patients,u,np.zeros((len(patients),28,2)))
        observed,_ = sensor(glucose,seed+index)
        actual = summaries(person.slice(14*STEPS,14*STEPS))
        preds = [summaries(person.slice(14*STEPS,14*STEPS).with_columns(pl.Series("CGM",g[14*STEPS:]))) for g in observed]
        metrics = {}
        for name in FIT_METRICS:
            values = np.array([p[name] for p in preds])
            lo,hi = np.nanpercentile(values,[5,95])
            metrics[name] = {"real": actual[name], "predictive_p05":lo,"predictive_p95":hi,
                             "covered": bool(lo<=actual[name]<=hi)}
        rows.append({"person":person["id"][0],"metrics":metrics,
                     "valid_fraction":float(np.mean((repair<=.001)&(invalid==0)))})
    return {"weeks":"weeks 3-4; parameters fitted on week 2 after week-1 warmup",
            "draws_per_person":8,"people":rows,
            "metric_coverage":{m:float(np.mean([r["metrics"][m]["covered"] for r in rows if "metrics" in r])) for m in FIT_METRICS},
            "warning":"Small particle intervals are an undercoverage diagnostic, not calibrated Bayesian intervals."}


def free_calendar(rt, patients, policies, days, seed, drift=True):
    """New event schedules; sensor-free physiology never reads real CGM."""
    n = len(patients)
    rng = np.random.default_rng(seed)
    u = np.zeros((n, 5, days*1440))
    carbs = np.zeros((n, days*STEPS))
    bolus = np.zeros_like(carbs)
    basal = np.zeros_like(carbs)
    latent = np.stack([daily_latents(days, seed+1000+i, drift) for i in range(n)])
    for i, (p, policy) in enumerate(zip(patients, policies)):
        u[i, 2] = p.parameters[15]
        u[i, 3] = p.basal_units_per_hour*1000./60.
        basal[i] = p.basal_units_per_hour/12.
        for day in range(days):
            for hour, share in ((7.5, .25), (12.5, .35), (18.5, .4)):
                minute = day*1440 + int(np.clip(hour*60 + rng.normal(0,40), 60, 1350))
                grams = policy["carbs_day"] * share * rng.lognormal(-.5*.25**2, .25)
                u[i, 1, minute:minute+15] += grams*1000./180.156/15.
                carbs[i, minute//5] += grams
                dose = (grams/policy["carb_ratio"] * rng.lognormal(-.5*.15**2, .15)
                        if policy["carb_ratio"] > 0 else 0.)
                u[i, 3, minute] += dose*1000.
                bolus[i, minute//5] += dose
    clean, repair, invalid = run(rt, patients, u, latent)
    observed, clipped = sensor(clean, seed+20000)
    frame = pl.concat([frame_from_arrays(observed[i], basal[i], bolus[i], carbs[i], p.name) for i,p in enumerate(patients)])
    return frame, {"repair_fraction_per_person": repair, "invalid_fraction_per_person": invalid,
                   "sensor_clipped_fraction": clipped,
                   "physiologically_accepted": int(np.sum((repair <= .001) & (invalid == 0))),
                   "total": n}


def two_sample(real: pl.DataFrame, synthetic: pl.DataFrame, seed: int) -> dict:
    """Day-summary C2ST, keeping entire people out of each classifier fit."""
    real, synthetic = day_frame(real), day_frame(synthetic)
    n = min(real.height, synthetic.height)
    real = real.sample(n, seed=seed)
    synthetic = synthetic.sample(n, seed=seed)
    columns = ["mean_g", "tbr70", "tar250"]
    x = np.vstack([real.select(columns).to_numpy(), synthetic.select(columns).to_numpy()])
    y = np.r_[np.zeros(n), np.ones(n)]
    groups = np.array(["real:"+s for s in real["id"]] + ["sim:"+s for s in synthetic["id"]])
    auc = []
    for train, test in StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(x,y,groups):
        model = RandomForestClassifier(n_estimators=100, min_samples_leaf=10, max_depth=6, n_jobs=2, random_state=seed)
        model.fit(x[train],y[train])
        auc.append(roc_auc_score(y[test], model.predict_proba(x[test])[:,1]))
    return {"representation": columns, "grouped_by_person": True, "fold_auc": auc,
            "mean_auc": float(np.mean(auc)), "warning": "Only a day-summary screen, not full raw-window/embedding qualification."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--real", type=Path, default=Path("data/input/metabonet/train.parquet"))
    parser.add_argument("--output", type=Path, default=Path("data/output/hovorka_posterior"))
    parser.add_argument("--calibration-people", type=int, default=16)
    parser.add_argument("--audit-people", type=int, default=64)
    parser.add_argument("--particles", type=int, default=32)
    parser.add_argument("--patients", type=int, default=80)
    parser.add_argument("--days", type=int, default=60)
    parser.add_argument("--seed", type=int, default=20261027)
    parser.add_argument("--selection-cache", type=Path, default=None,
                        help="Reuse/save an extracted cohort, requiring the same frozen selection settings")
    args = parser.parse_args()
    if min(args.calibration_people, args.audit_people, args.particles, args.patients) < 3 or args.days < 30:
        parser.error("need >=3 people/particles per group and >=30 days")
    began = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.selection_cache and args.selection_cache.exists():
        selection = json.loads(args.selection_cache.with_suffix(".json").read_text(encoding="utf-8"))
        expected = {"count":args.calibration_people+args.audit_people,"days":max(28,args.days),"seed":args.seed,
                    "real":str(args.real.resolve())}
        if selection["cache_settings"] != expected:
            raise ValueError("Selection cache settings differ from requested frozen cohort")
        cached = pl.read_parquet(args.selection_cache)
        lookup = {p["id"][0]:p for p in cached.partition_by("id",maintain_order=True)}
        people = [lookup[uid] for uid in selection["selected_ids"]]
    else:
        people, selection = read_people(args.real, args.calibration_people+args.audit_people, max(28,args.days), args.seed)
        if args.selection_cache:
            args.selection_cache.parent.mkdir(parents=True,exist_ok=True)
            pl.concat(people).write_parquet(args.selection_cache)
            selection["cache_settings"] = {"count":len(people),"days":max(28,args.days),"seed":args.seed,
                                           "real":str(args.real.resolve())}
            args.selection_cache.with_suffix(".json").write_text(json.dumps(selection,indent=2),encoding="utf-8")
    calibration, audit = people[:args.calibration_people], people[args.calibration_people:]
    rt = runtime(args.upstream)
    bodies = load_patients(args.upstream)
    solver_check = verify_solver(rt,bodies[0])
    posterior, fit_info = fit(rt, bodies, calibration, args.particles, args.seed)
    (args.output/"posterior.json").write_text(json.dumps(clean_json({"axes": AXES, "particles": posterior,
        "fit": fit_info, "selection": selection}), indent=2), encoding="utf-8")
    held_weeks = held_week_check(rt,posterior,bodies,calibration,args.seed+2)
    challenge_patients, _, _ = draw_population(posterior,bodies,calibration,500,args.seed+3)
    challenge = challenges(rt,challenge_patients)
    (args.output/"qualification.json").write_text(json.dumps(clean_json({"solver_check":solver_check,
        "fit":fit_info,"held_weeks":held_weeks,"challenge":challenge}),indent=2,allow_nan=False),encoding="utf-8")
    print(f"500-candidate challenge: {challenge['accepted']} accepted",flush=True)
    patients, policies, picks = draw_population(posterior, bodies, calibration, args.patients, args.seed+1)
    frames, numerical = [], []
    for calendar_seed in (args.seed+7, args.seed+29):
        frame, num = free_calendar(rt, patients, policies, args.days, calendar_seed)
        frame.write_parquet(args.output/f"calendar_{calendar_seed}.parquet")
        frames.append(frame)
        numerical.append(num)
        print(f"calendar {calendar_seed}: {frame.height} rows, {num['physiologically_accepted']}/{len(patients)} numerical acceptance", flush=True)
    # Audit is opened only after the posterior and generated calendars are saved.
    real_metrics = [summaries(p) for p in audit]
    synth_metrics = [summaries(p) for p in frames[0].partition_by("id", maintain_order=True)]
    rows, passed = compare(real_metrics, synth_metrics)
    real_frame = pl.concat(audit)
    daily = day_frame(frames[0])
    report = {"model": "extended Hovorka + joint ABC importance posterior + correlated daily latents",
        "upstream_commit": upstream_commit(args.upstream), "upstream_license": "GPL-3.0 (external checkout)",
        "settings": {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        "solver_check":solver_check,
        "selection": selection, "calibration_ids": [p["id"][0] for p in calibration],
        "audit_ids": [p["id"][0] for p in audit], "fit": fit_info,
        "held_weeks": held_weeks, "challenge": challenge,
        "posterior_unique_selected_particles": len(np.unique(picks)),
        "realism_gate": {"passed": passed, "rows": rows},
        "numerical": numerical, "variability": {"real": spread(day_frame(real_frame)), "synthetic": spread(daily)},
        "saturation": saturation(daily, holdout=14, lengths=(7,14,21,30,45)),
        "second_calendar": calendar_separation(daily, day_frame(frames[1])),
        "duplicates": duplicate_screen(frames[0]), "c2st": two_sample(real_frame, frames[0], args.seed),
        "capacity": {"target_rows": pl.scan_parquet(args.real).select(pl.len()).collect().item(),
                     "generated_rows": sum(f.height for f in frames),
                     "qualified_distinct_people": None, "forecast_utility_tested": False,
                     "train_size_quality_supported": False,
                     "required_people_at_30_useful_days": math.ceil(132772529/(30*288))},
        "limitations": ["Finite ABC particles, no MCMC convergence or calibrated credible intervals",
                        "Four joint axes; identifiability and challenge packing remain unqualified",
                        "Unlogged meals and controller confounding can bias fitted physiology",
                        "Daily latent covariance and sensor are fixed hypotheses, not fitted",
                        "Free-living policy is open-loop; no real CGM replay or future forecast covariates",
                        "Selected complete pump records do not represent all train.parquet people",
                        "No qualified output-space population count or forecast utility evidence"],
        "seconds": time.perf_counter()-began}
    (args.output/"result.json").write_text(json.dumps(clean_json(report), indent=2, allow_nan=False), encoding="utf-8")
    (args.output/"realism.md").write_text(render_markdown(rows, passed), encoding="utf-8")
    print(json.dumps(clean_json({k: report[k] for k in ("variability", "saturation", "second_calendar", "c2st", "seconds")}), indent=2))


if __name__ == "__main__":
    main()
