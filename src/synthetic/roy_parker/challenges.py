"""Bounded short-challenge probes, not a free-living cohort generator.

Exercise is the short-bout part of Roy & Parker 2007; the prolonged glycogen
depletion equation is deliberately not implemented. FFA equations and the
nominal example parameters follow the APMonitor model attributed to Roy &
Parker 2006. These inputs are exploratory, not a clinical validation dataset.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from synthetic.py_mgipsim.posterior import clean_json


def exercise_rhs(t, x, intensity):
    """I, remote X, glucose, exercise production/uptake/removal, activity."""
    insulin, remote, glucose, production, uptake, removal, activity = x
    # Nominal values in Roy & Parker 2007 Tables 1–2.
    ib, gb, weight, volume = 12.2, 80., 70., 117.
    p1,p2,p3,p4,n = .035,.05,.000028,.098,.142
    a1,a2,a3,a4,a5,a6 = .00158,.056,.00195,.0485,.00125,.075
    basal = n*ib/p4
    return np.array([-n*insulin+p4*basal-removal,
        -p2*remote+p3*(insulin-ib),
        -p1*(glucose-gb)-remote*glucose+weight/volume*(production-uptake),
        a1*activity-a2*production, a3*activity-a4*uptake,
        a5*activity-a6*removal, .8*(intensity-activity)])


def ffa_rhs(t, x, insulin_input, glucose_input, ffa_effect=True):
    """APMonitor published six-state type-1 model, inputs in its units."""
    insulin,remote,glucose,lipolysis_insulin,ffa,remote_ffa=x
    p1,p2,p3,p4,p5,p6,p7,p8=.068,.037,.000012,1.3,.000568,.00006,.03,4.5
    p9=.00021*np.exp(-.0055*glucose)
    gb,fb,zb=98.,380.,380.
    ffa_coupling = p6*(glucose*remote_ffa-gb*zb) if ffa_effect else 0.
    return np.array([-.142*insulin+p5*insulin_input,
      -p2*remote+p3*insulin,
      -p1*(glucose-gb)-p4*remote*glucose+ffa_coupling+glucose_input/117.,
      -.17*lipolysis_insulin+.00001*insulin,
      -p7*(ffa-fb)-p8*lipolysis_insulin*ffa+p9*(ffa*glucose-fb*gb),
      -.03*(remote_ffa-zb)+.02*(ffa-fb)])


def segmented(rhs, initial, segments):
    """Integrate each constant-input interval without crossing discontinuities."""
    trajectories=[]; state=np.asarray(initial,dtype=float)
    for start,end,inputs in segments:
        times=np.arange(start,end+1,dtype=float)
        solution=solve_ivp(lambda t,y:rhs(t,y,*inputs),(start,end),state,t_eval=times,
                           rtol=1e-8,atol=1e-9,max_step=1.)
        if not solution.success or not np.isfinite(solution.y).all():
            raise RuntimeError(solution.message)
        trajectories.append(solution.y[:,:-1]); state=solution.y[:,-1]
    return np.concatenate(trajectories+[state[:,None]],axis=1)


def exercise_trial(intensity):
    return segmented(exercise_rhs,[12.2,0,80,0,0,0,0],
                     [(0,60,(0.,)),(60,105,(intensity,)),(105,360,(0.,))])


def ffa_trial(effect=True, stimulation=True):
    # Inputs are the APMonitor model's u1/u2 units; pulses are an artificial
    # diagnostic, not a patient meal/bolus model.
    insulin=3000. if stimulation else 0.
    glucose=1000. if stimulation else 0.
    return segmented(ffa_rhs,[0,0,98,0,380,380],
                     [(0,60,(0.,0.,effect)),(60,120,(insulin,glucose,effect)),
                      (120,180,(insulin,0.,effect)),(180,480,(0.,0.,effect))])


def main():
    rest=exercise_trial(0.)
    activity={str(level):exercise_trial(float(level)) for level in (22,42,62)}
    base=ffa_trial(stimulation=False)
    dynamic=ffa_trial(effect=True)
    disabled=ffa_trial(effect=False)
    report={"exercise":{
       "scope":"45-minute short bouts only; no glycogen-depletion extension",
       "input":"percentage-point increase in oxygen uptake above basal, not heart rate",
       "rest_max_glucose_deviation_mgdl":float(np.max(np.abs(rest[2]-80))),
       "cases":{level:{"nadir_glucose_mgdl":float(np.min(v[2])),
           "end_exercise_glucose_mgdl":float(v[2,105]),
           "end_exercise_insulin":float(v[0,105]),
           "end_exercise_production_mg_kg_min":float(v[3,105]),
           "end_exercise_uptake_mg_kg_min":float(v[4,105]),
           "glucose_at_360_mgdl":float(v[2,-1])} for level,v in activity.items()},
       "limitations":"Numerical sign/recovery probe, no real exercise events or long free-living cohort"},
      "ffa":{
       "source":"APMonitor example attributed to Roy-Parker 2006; nominal parameters, IV inputs",
       "baseline_max_glucose_deviation_mgdl":float(np.max(np.abs(base[2]-98))),
       "pulse_ffa_min":float(np.min(dynamic[4])),
       "pulse_ffa_max":float(np.max(dynamic[4])),
       "pulse_glucose_peak_dynamic_ffa":float(np.max(dynamic[2])),
       "pulse_glucose_peak_ffa_effect_disabled":float(np.max(disabled[2])),
       "max_abs_glucose_difference_mgdl":float(np.max(np.abs(dynamic[2]-disabled[2]))),
       "min_state":float(np.min(dynamic)),
       "limitations":"Controlled numerical challenge only; no SC insulin, no meal model, no FFA observations or calibrated population"}}
    out=Path("docs/synthetic/ROY_PARKER_CHALLENGES.json")
    out.write_text(json.dumps(clean_json(report),indent=2,allow_nan=False),encoding="utf8")
    print(json.dumps(clean_json(report),indent=2))


if __name__ == "__main__":
    main()
