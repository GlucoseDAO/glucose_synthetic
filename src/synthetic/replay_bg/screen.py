"""Bounded real-calibrated, free-calendar ReplayBG population screen.

Uses the upstream GPL checkout explicitly. MAP is intentionally bounded to one
start and 1,500 evaluations; this is a pilot, not the upstream 128-start MAP.
"""
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from scipy.optimize import minimize

from synthetic.py_mgipsim.posterior import clean_json, sensor, summaries, two_sample
from synthetic.py_mgipsim.free_living_probe import calendar_separation, duplicate_screen
from synthetic.realism import compare
from synthetic.uva_padova.long_stay_probe import day_frame, saturation, spread

STEPS = 288


def upstream_data(frame: pl.DataFrame) -> pd.DataFrame:
    """MetaboNet 5-minute bin totals -> ReplayBG rates in U/min and g/min."""
    t = pd.to_datetime(frame["date"].to_numpy())
    hour = t.hour.to_numpy()
    meal = frame["carbs"].fill_null(0).to_numpy()
    labels = np.where(meal > 0,
                      np.where((hour >= 4) & (hour < 11), "B", np.where(hour < 17, "L", "D")), "")
    return pd.DataFrame({"t":t, "glucose":frame["CGM"].to_numpy(),
        "basal":frame["basal"].fill_null(0).to_numpy()/5,
        "bolus":frame["bolus"].fill_null(0).to_numpy()/5,
        "cho":meal/5,
        "cho_label":labels, "bolus_label":np.full(len(frame),"C")})


def calendar(person: pl.DataFrame, days: int, seed: int) -> pd.DataFrame:
    """New schedule from calibration-period aggregate budgets, not real CGM."""
    rng = np.random.default_rng(seed)
    sample = person.slice(0,14*STEPS)
    daily_carbs = float(sample["carbs"].fill_null(0).sum())/14
    daily_bolus = float(sample["bolus"].fill_null(0).sum())/14
    basal = float(sample["basal"].fill_null(0).median())
    n = days*STEPS
    carb = np.zeros(n)
    bolus = np.zeros(n)
    for day in range(days):
        for hour, share in ((7.5,.25),(12.5,.35),(18.5,.4)):
            pos = day*STEPS + int(np.clip((hour*60+rng.normal(0,40))/5,12,270))
            factor = float(rng.lognormal(-.5*.25**2,.25))
            carb[pos] += daily_carbs*share*factor
            bolus[pos] += daily_bolus*share*factor*float(rng.lognormal(-.5*.15**2,.15))
    dates = np.datetime64("2021-01-01", "us") + np.arange(n)*np.timedelta64(5,"m")
    frame = pl.DataFrame({"date":dates,"CGM":np.full(n,np.nan),"basal":np.full(n,basal),
                         "bolus":bolus,"carbs":carb})
    data = upstream_data(frame).drop(columns=["glucose"])
    return data


def as_frame(data: pd.DataFrame, glucose: np.ndarray, person_id: str) -> pl.DataFrame:
    return pl.DataFrame({"id":[person_id]*len(data),"date":data["t"].to_numpy(),
        "CGM":glucose, "basal":data["basal"].to_numpy()*5,
        "bolus":data["bolus"].to_numpy()*5, "carbs":data["cho"].to_numpy()*5,
        "source_file":["SIM-ReplayBG"]*len(data)})


def fit_one(person, model_class, data_class, env, maxfev):
    # First week fits model; no audit person enters fitting. Seven days is a
    # bounded mismatch to ReplayBG's mostly short-horizon use and is reported.
    data = upstream_data(person.slice(0,7*STEPS))
    if data.cho.sum() <= 0 or data.bolus.sum() <= 0:
        return None, {"failure":"no meal or bolus in first week"}
    model = model_class(data=data,bw=70.,environment=env,is_twin=True)
    inputs = data_class(data=data,model=model,environment=env)
    start = model.start_guess.copy()
    # Search in dimensionless units to handle parameters spanning orders of magnitude.
    scale = np.maximum(np.abs(start),np.where(model.start_guess_sigma > 0,model.start_guess_sigma,1.))
    def objective(z):
        value = model.neg_log_posterior(start + z*scale,inputs)
        return float(value) if np.isfinite(value) else 1e100
    initial = objective(np.zeros(len(start)))
    result = minimize(objective,np.zeros(len(start)),method="Nelder-Mead",
                      options={"maxfev":maxfev,"maxiter":maxfev,"initial_simplex":
                               np.vstack([np.zeros(len(start)),np.eye(len(start))*.08])})
    score = objective(result.x)
    if not np.isfinite(score) or score >= 1e99:
        return None,{"failure":"no finite posterior fit","initial_objective":initial}
    model.neg_log_posterior(start+result.x*scale,inputs)  # apply winning parameters
    pred = model.simulate(inputs,"twinning",None,None)[::5]
    actual = data.glucose.to_numpy()
    valid = np.isfinite(actual) & np.isfinite(pred) & (actual>0)
    diagnostic = {"person":str(person["id"][0]),"nfev":int(result.nfev),
        "optimizer_converged":bool(result.success),"objective":score,
        "initial_objective":initial,"fit_mard":float(np.mean(np.abs(pred[valid]-actual[valid])/actual[valid])*100),
        "parameters":{str(k):float(v) for k,v in zip(model.unknown_parameters,start+result.x*scale)}}
    return copy.deepcopy(model.model_parameters),diagnostic


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream",type=Path,required=True)
    p.add_argument("--real-cache",type=Path,default=Path("data/cache/hovorka_posterior_real_v1.parquet"))
    p.add_argument("--output",type=Path,default=Path("data/output/replay_bg_screen"))
    p.add_argument("--people",type=int,default=16)
    p.add_argument("--days",type=int,default=45)
    p.add_argument("--maxfev",type=int,default=1500)
    p.add_argument("--seed",type=int,default=20261027)
    args = p.parse_args()
    if not 1 <= args.people <= 16 or args.days < 30:
        p.error("people must be 1..16 and days >=30")
    began = time.perf_counter()
    sys.path.insert(0,str(args.upstream.resolve()))
    from py_replay_bg.environment import Environment
    from py_replay_bg.data import ReplayBGData
    from py_replay_bg.model.t1d_model_multi_meal import T1DModelMultiMeal
    commit = subprocess.run(["git","rev-parse","HEAD"],cwd=args.upstream,check=True,capture_output=True,text=True).stdout.strip()
    args.output.mkdir(parents=True,exist_ok=True)
    env = Environment(blueprint="multi-meal",save_folder=str(args.output.resolve()),yts=5,seed=args.seed,plot_mode=False,verbose=False)
    selection = json.loads(args.real_cache.with_suffix(".json").read_text(encoding="utf8"))["selected_ids"]
    raw = pl.read_parquet(args.real_cache)
    people = {part["id"][0]:part for part in raw.partition_by("id",maintain_order=True)}
    calibration = [people[uid] for uid in selection[:args.people]]
    audit = [people[uid] for uid in selection[16:]]
    fitted=[]; fits=[]
    for i,person in enumerate(calibration):
        parameters,info = fit_one(person,T1DModelMultiMeal,ReplayBGData,env,args.maxfev)
        fits.append(info)
        if parameters is not None:
            fitted.append((i,person,parameters))
        print(f"fit {i+1}/{len(calibration)}: {info}",flush=True)
    if len(fitted)<3:
        raise RuntimeError(f"Only {len(fitted)} valid fits; cannot perform population comparison")
    frames=[]; diagnostics=[]
    for calendar_index in range(2):
        result=[]; numerics=[]
        for i,person,parameters in fitted:
            data = calendar(person,args.days,args.seed+calendar_index*10000+i)
            model = T1DModelMultiMeal(data=data,bw=70.,environment=env,is_twin=False)
            model.model_parameters = copy.deepcopy(parameters)
            model.model_parameters.G0 = model.model_parameters.Gb
            inputs = ReplayBGData(data=data,model=model,environment=env)
            clean = model.simulate(inputs,"twinning",None,None)[::5]
            finite = np.isfinite(clean)
            invalid = (~finite) | (clean <= 0)
            observed,clip = sensor(clean[None,:],args.seed+20000+calendar_index*10000+i)
            numerics.append({"person":i,"invalid_fraction":float(np.mean(invalid)),
                             "sensor_clipped_fraction":clip,"clean_min":float(np.nanmin(clean)),
                             "clean_max":float(np.nanmax(clean))})
            result.append(as_frame(data,observed[0],f"replay_{i:03d}"))
        frame=pl.concat(result)
        frame.write_parquet(args.output/f"calendar_{calendar_index}.parquet")
        frames.append(frame); diagnostics.append(numerics)
        print(f"calendar {calendar_index}: {frame.height} rows",flush=True)
    rows,passed = compare([summaries(p) for p in audit],
                          [summaries(p) for p in frames[0].partition_by("id",maintain_order=True)])
    d0,d1=day_frame(frames[0]),day_frame(frames[1])
    output={"model":"ReplayBG multi-meal, bounded one-start MAP","upstream_commit":commit,
      "upstream_license":"GPL-3.0, external checkout","fit":fits,"diagnostics":diagnostics,
      "settings":{"calibration_people":len(calibration),"finite_fits":len(fitted),
        "optimizer_converged_fits":sum(info.get("optimizer_converged",False) for info in fits),
        "audit_people":len(audit),"days":args.days,"calendars":2,"seed":args.seed,
        "maxfev":args.maxfev,"body_weight_kg_assumed":70.,"fit_days":7,
        "behavior_calibration_days":14,"dose_policy":"open-loop, 3 meals/day, no rescue",
        "sensor":"AR(1) SD 7 mg/dL, clipped 40-400"},
      "realism_gate":{"passed":passed,"rows":rows},
      "variability":{"real":spread(day_frame(pl.concat(audit))),"synthetic":spread(d0)},
      "saturation":saturation(d0,holdout=10,lengths=(7,14,21,30)),
      "second_calendar":calendar_separation(d0,d1,args.seed),"duplicates":duplicate_screen(frames[0]),
      "c2st":two_sample(pl.concat(audit),frames[0],args.seed),
      "capacity":{"target_rows":132772529,"generated_rows":sum(x.height for x in frames),
        "qualified_distinct_people":None,"forecast_utility_tested":False},
      "limitations":["single bounded MAP start, not converged posterior or upstream 128-start MAP",
         "70 kg fixed because cache has no body weights","free-living policy is an exploratory wrapper",
         "meal labels inferred from clock; unlogged meals and closed-loop insulin confound fitting",
         "accepted calibration people are selected, 64 audit people are disjoint",
         "No demonstrated independent virtual population, multimonth support, or forecasting utility"],
      "seconds":time.perf_counter()-began}
    (args.output/"result.json").write_text(json.dumps(clean_json(output),indent=2,allow_nan=False),encoding="utf8")
    print(json.dumps(clean_json({k:output[k] for k in ("settings","variability","saturation","second_calendar","c2st")}),indent=2))


if __name__ == "__main__":
    main()
