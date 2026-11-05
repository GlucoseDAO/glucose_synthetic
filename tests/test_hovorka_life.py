"""Food and perception must be causal, unit-aware, and conserve physical mass."""
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from synthetic.hovorka_hybrid.calibrated import TreatmentProfile
from synthetic.hovorka_hybrid.life import calendar_life, fit_life, life_engines, execute_life
from synthetic.hovorka_hybrid.model import ClinicalProfile, MMOL_PER_GRAM, STEPS, anchor_body, initial_states


def pattern(hour=12):
    hours=np.zeros(24);hours[hour]=1
    return {"hour_probabilities":hours.tolist(),"count_probabilities":[1.,0,0,0,0,0,0,0],"mark_log_sd":.3}


def test_physical_food_perception_and_recorded_units_are_separate():
    p=ClinicalProfile("A",.5,16.,240.,1.,120.)
    t=TreatmentProfile("A",20.,5.,.8,12.,12,1.5)
    rate,reported,dose,perceived,actual=calendar_life(p,t,pattern(),10,42,
        {"day_log_carb_phi":.4,"day_log_carb_sd":.4},15.)
    np.testing.assert_allclose(rate.sum()*5/MMOL_PER_GRAM,actual.sum())
    np.testing.assert_allclose(reported,perceived/15)
    assert not np.array_equal(actual,perceived)
    np.testing.assert_allclose(dose/.05,np.round(dose/.05),atol=1e-10)
    assert dose.sum()>0


def test_late_doses_do_not_move_backwards_when_the_horizon_ends():
    p=ClinicalProfile("A",.5,120.,120.,1.,120.)
    t=TreatmentProfile("A",10.,5.,.8,12.,12,1.5)
    for seed in range(5):
        short=calendar_life(p,t,pattern(23),2,seed,{"day_log_carb_phi":.4,"day_log_carb_sd":.4})
        long=calendar_life(p,t,pattern(23),3,seed,{"day_log_carb_phi":.4,"day_log_carb_sd":.4})
        for a,b in zip(short,long,strict=True):np.testing.assert_array_equal(a,b[:2*STEPS])


def test_food_prior_and_recording_hypotheses_use_only_calibration_prefix():
    n=28*STEPS
    dates=np.datetime64("2020-01-01","us")+np.arange(n)*np.timedelta64(5,"m")
    frames=[];profiles=[];policies=[]
    for j,budget in enumerate((90.,150.,220.,15.)):
        carbs=np.zeros(n);bolus=np.zeros(n)
        for d in range(28):
            for k in (90,150,225):
                carbs[d*STEPS+k]=budget/3
                bolus[d*STEPS+k]=(j+1)*2.
        frames.append(pl.DataFrame({"id":[str(j)]*n,"date":dates,"carbs":carbs,"bolus":bolus,
            "CGM":np.full(n,120.),"basal":np.full(n,.05)}))
        profiles.append(ClinicalProfile(str(j),.6,budget,max(budget,120),1.,120.))
        policies.append(TreatmentProfile(str(j),6*(j+1),3,.8,12,12,1.5))
    a=fit_life(frames,profiles,policies)
    changed=[f.with_columns(pl.when(pl.int_range(pl.len())>=14*STEPS).then(9999.)
                           .otherwise(pl.col("carbs")).alias("carbs")) for f in frames]
    assert fit_life(changed,profiles,policies)==a
    assert any(h["record_unit_scale"]==15 for h in a["food_hypotheses"][3])
    assert not any(h["record_unit_scale"]!=1 for h in a["food_hypotheses"][0])


def test_fast_slow_routing_and_reported_rescue_units():
    pytest.importorskip("numba")
    upstream=Path("data/cache/py-mgipsim")
    if not upstream.exists():pytest.skip("Explicit upstream checkout unavailable")
    from synthetic.py_mgipsim.posterior import runtime
    from synthetic.py_mgipsim.capacity_probe import load_patients
    rt=runtime(upstream)
    p=ClinicalProfile("A",.8,16.,240.,1.,120.)
    policy=TreatmentProfile("A",20.,8.,.8,12.,12,1.5)
    patient,_=anchor_body(rt.model,load_patients(upstream)[0],p,"test")
    engines,mixed=life_engines(rt.model.model)
    state=initial_states(rt,[patient])
    u=np.zeros((1,5));u[0,1]=1.;u[0,2]=patient.parameters[15];u[0,3]=.8*1000/60
    routed=u.copy();routed[:,0]+=.4*routed[:,1];routed[:,1]*=.6
    np.testing.assert_allclose(mixed(state.copy(),0.,patient.parameters[None],u),
        rt.model.model(state.copy(),0.,patient.parameters[None],routed))
    zero=np.zeros((1,STEPS));noise=zero.copy();noise[0,0]=-60
    out,_=execute_life(rt,engines,[patient],[p],[policy],[.4],[15.],
                      (zero,zero,zero,zero,zero,noise))
    assert out[8][0]>=1
    assert np.isclose(out[4][0,0],12/15)
