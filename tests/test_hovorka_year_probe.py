"""Long stays must preserve continuity, mass and local numerical visibility."""
from pathlib import Path
import numpy as np
import pytest

from synthetic.hovorka_hybrid.calibrated import TreatmentProfile, make_integrator_v2, policy_array
from synthetic.hovorka_hybrid.model import ClinicalProfile, STEPS, MMOL_PER_GRAM, anchor_body, initial_states
from synthetic.hovorka_hybrid.population import record_inputs
from synthetic.hovorka_hybrid.year_probe import annual_derivative, climate, trend_inputs


def test_year_trend_preserves_prefix_mass_and_sensor_innovations():
    p=[ClinicalProfile('A',.7,100.,160.,.6,120.)]
    t=[TreatmentProfile('A',20.,8.,.8,12.,12,1.5)]
    fit={'day_log_carb_phi':.4,'day_log_carb_sd':.4}
    base=record_inputs(p,t,[(0,0)],5,42,fit)
    out=trend_inputs(base,.5)
    short=trend_inputs(tuple(x[:,:3*STEPS] for x in base),.5)
    for a,b in zip(short,out,strict=True):np.testing.assert_array_equal(a,b[:,:3*STEPS])
    for d in range(5):
        expected=base[3][:,d*STEPS:(d+1)*STEPS].sum()*np.exp(.06*.5*climate(d-7+.5))
        np.testing.assert_allclose(out[3][:,d*STEPS:(d+1)*STEPS].sum(),expected)
    np.testing.assert_allclose(out[0].sum()*5/MMOL_PER_GRAM,out[3].sum())
    np.testing.assert_array_equal(out[4],base[4])
    np.testing.assert_allclose(out[2]/.05,np.round(out[2]/.05),atol=1e-10)
    for a,b in zip(trend_inputs(base,0),base,strict=True):np.testing.assert_array_equal(a,b)


def upstream_runtime():
    pytest.importorskip('numba')
    path=Path('data/cache/py-mgipsim')
    if not path.exists():pytest.skip('Explicit upstream checkout unavailable')
    from synthetic.py_mgipsim.posterior import runtime
    from synthetic.py_mgipsim.capacity_probe import load_patients
    rt=runtime(path);profile=ClinicalProfile('A',.8,120.,120.,1.,120.)
    patient,_=anchor_body(rt.model,load_patients(path)[0],profile,'test')
    return rt,patient


def test_annual_driver_changes_only_declared_parameters_and_routes():
    rt,patient=upstream_runtime();state=initial_states(rt,[patient]);p=patient.parameters[None]
    u=np.zeros((1,5));u[:,1]=1;u[:,2]=p[:,15];u[:,3]=.8*1000/60
    wrapped=annual_derivative(rt.model.model)
    for amplitude in (0.,.5):
        meta=climate(30.25);manual=p.copy();manual[:,:2]*=np.exp(-.1*amplitude*meta)
        manual[:,[8,34]]*=np.exp(.04*amplitude*meta)
        forcing=u.copy();forcing[:,0]+=.4*u[:,1];forcing[:,1]*=.6
        result=wrapped.py_func(state.copy(),(30.25+7)*1440,np.column_stack((p,[amplitude])),u)
        np.testing.assert_allclose(result,rt.model.model(state.copy(),0.,manual,forcing),atol=1e-12)


def test_daily_telemetry_matches_original_solver_and_aggregate_counts():
    rt,patient=upstream_runtime();n=STEPS+7;zero=np.zeros((1,n));noise=zero.copy();noise[0,0]=400;noise[0,-1]=-100
    policy=TreatmentProfile('A',20.,8.,.8,12.,12,1.5)
    args=(initial_states(rt,[patient]),patient.parameters[None],zero,zero,zero,zero,noise,
          np.array([.8]),np.array([50.]),np.array([120.]),policy_array([policy]))
    plain=make_integrator_v2(rt.model.model)(*args)
    traced=make_integrator_v2(rt.model.model,track_daily=True)(*args)
    for a,b in zip(plain,traced[:9],strict=True):np.testing.assert_array_equal(a,b)
    trace=traced[9];assert trace.shape==(4,1,2)
    np.testing.assert_allclose(trace[0].sum(1)/(n*5*4),traced[5])
    np.testing.assert_allclose(trace[1].sum(1)/(n*5),traced[6])
    np.testing.assert_allclose(trace[2].sum(1)/n,traced[7])
    np.testing.assert_allclose(trace[3].sum(1),traced[8])
