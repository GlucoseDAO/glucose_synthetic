"""Short Wang–Li–Kuang type-1 delay-equation challenge, no cohort claims.

The f2–f5 forms and nominal parameter table are described in Wang et al. 2008,
doi:10.1080/17513750802101927. The two-delay T1D form follows Wang et al. 2007,
doi:10.1016/j.mbs.2007.05.008. Inputs here are illustrative direct plasma fluxes.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit


def glucose_flux(glucose_mg: float, insulin_uptake_mU: float, insulin_liver_mU: float) -> float:
    """Net glucose flux mg/min, using whole-body glucose and insulin amounts."""
    f2 = 72.*(-np.expm1(-glucose_mg/(144.*10.)))
    f3 = glucose_mg/(1000.*10.)
    z = max(insulin_uptake_mU,0.)/80.*(1./11.+1./(.2*100.))
    power = z**1.77
    f4 = 40.+900.*power/(1.+power)
    f5 = 180.*expit(-.29*(insulin_liver_mU/3.-26.))
    return -f2-f3*f4+f5


def simulate(dt: float=.25, uptake_delay_min: float=5., liver_delay_min: float=15.):
    """Forward Euler method of steps; equal constant prehistory, no CGM model."""
    for delay in (uptake_delay_min,liver_delay_min):
        if abs(delay/dt-round(delay/dt))>1e-8:
            raise ValueError("delay must be an integer multiple of integration step")
    insulin0=30.  # mU in accessible insulin compartment; illustrative
    glucose0=brentq(lambda g:glucose_flux(g,insulin0,insulin0),1.,100000.)
    n=round(480/dt)+1
    glucose=np.empty(n); insulin=np.empty(n)
    glucose[0]=glucose0; insulin[0]=insulin0
    k1=round(uptake_delay_min/dt); k2=round(liver_delay_min/dt)
    for k in range(n-1):
        t=k*dt
        delayed_u=insulin[k-k1] if k>=k1 else insulin0
        delayed_l=insulin[k-k2] if k>=k2 else insulin0
        # Direct glucose infusion 18g/60min and illustrative insulin pulse;
        # neither is an unannounced future forecasting feature.
        gin=300. if 60.<=t<120. else 0.
        iin=.0076*insulin0 + (.5 if 60.<=t<120. else 0.)
        glucose[k+1]=glucose[k]+dt*(gin+glucose_flux(glucose[k],delayed_u,delayed_l))
        insulin[k+1]=insulin[k]+dt*(iin-.0076*insulin[k])
    return np.arange(n)*dt,glucose/100.,insulin


def main():
    t,g,i=simulate()
    _,fine,_=simulate(dt=.125)
    _,instant,_=simulate(uptake_delay_min=0.,liver_delay_min=0.)
    baseline=float(g[0]); peak=float(np.max(g)); peak_time=float(t[np.argmax(g)])
    result={"model":"Wang-Li-Kuang two-delay type-1 glucose/insulin core",
      "scope":"one artificial 18g direct glucose infusion plus insulin perturbation; no SC absorption, CGM, population or real-person fit",
      "parameters":{"basal_insulin_amount_mU":30.,"decay_per_min":.0076,"uptake_delay_min":5.,"liver_delay_min":15.},
      "baseline_glucose_mgdl":baseline,"glucose_peak_mgdl":peak,"peak_minute":peak_time,
      "insulin_peak_mU":float(np.max(i)),"minimum_glucose_mgdl":float(np.min(g)),
      "final_glucose_mgdl":float(g[-1]),"nonfinite_values":int((~np.isfinite(g)).sum()+(~np.isfinite(i)).sum()),
      "max_difference_delays_vs_zero_mgdl":float(np.max(np.abs(g-instant))),
      "max_difference_halved_step_mgdl":float(np.max(np.abs(g-fine[::2]))),
      "limitations":"Published kinetic forms with illustrative infusion units; no directly validated CGM/insulin population or model of meal/SC absorption."}
    Path('docs/synthetic/WANG_DELAY_CHALLENGE.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
