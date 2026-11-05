"""Isolated E-DES 2015 gastric-emptying component, not the full T1D model."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp


def gut_challenge(dose_grams: float = 50., duration_min: int = 480):
    """Weibull stomach emptying + first-order intestinal uptake (Maas et al.)."""
    k1, k2, shape = .0145, .276, 1.34  # healthy nominal parameter set
    def f(t,y):
        rate = shape*k1**shape*t**(shape-1)*np.exp(-(k1*t)**shape)*dose_grams
        return [rate-k2*y[0], k2*y[0]]
    t=np.arange(duration_min+1,dtype=float)
    out=solve_ivp(f,(0,duration_min),[0.,0.],t_eval=t,rtol=1e-9,atol=1e-10,max_step=1.)
    if not out.success:
        raise RuntimeError(out.message)
    return t,out.y


def main():
    t,y=gut_challenge(); gut,absorbed=y
    def when(fraction):
        return float(np.interp(fraction*50.,absorbed,t))
    result={"model":"E-DES 2015 gastric emptying and intestinal uptake component",
      "scope":"50g single meal using healthy-person nominal parameters; not a T1D physiology or cohort screen",
      "dose_g":50.,"absorbed_at_480_minutes_g":float(absorbed[-1]),
      "peak_intestinal_uptake_g_per_min":float(.276*np.max(gut)),
      "peak_minute":int(np.argmax(gut)),"time_10_percent_absorbed_min":when(.1),
      "time_50_percent_absorbed_min":when(.5),"time_90_percent_absorbed_min":when(.9),
      "limitations":"Original parameters validated on healthy OGTT; T1D insulin PK/population and long free-living data require separate implementation and validation."}
    Path('docs/synthetic/EDES_MEAL_CHALLENGE.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
