"""The acceleration must preserve the installed simulator equations and trajectories."""
import numpy as np
import pytest


def test_installed_derivative_and_short_trajectory_equivalence():
    pytest.importorskip('numba')
    from synthetic.generators.uva_padova import simulate_cohort,Tuning,_tables
    from simglucose.patient.t1dpatient import T1DPatient,Action
    from synthetic.uva_padova.compiled_callback import install
    original=T1DPatient.model
    tuning=Tuning.from_json('docs/synthetic/generator_config_v5.json')
    before,_=simulate_cohort(n_people=1,days=1,seed=921,workers=1,tuning=tuning,start_jitter_days=0)
    install();patients,_,_=_tables();params=patients.iloc[0].copy()
    for multiplier in (1.,1.1):
        p=params.copy();p.kp1*=multiplier;p.Vmx*=multiplier
        for cho in (0.,2.,15.):
            x=np.maximum(np.arange(13)*15.,1.)
            a=Action(CHO=cho,insulin=.04)
            np.testing.assert_allclose(T1DPatient.model(0.,x,a,p,50.,20.),original(0.,x,a,p,50.,20.),rtol=1e-12,atol=1e-12)
    after,_=simulate_cohort(n_people=1,days=1,seed=921,workers=1,tuning=tuning,start_jitter_days=0)
    for col in ('CGM','basal','bolus','carbs'):
        np.testing.assert_allclose(after[col].to_numpy(),before[col].to_numpy(),rtol=0,atol=1e-6,equal_nan=True)


def test_fixed_step_matches_adaptive_and_half_step_over_multiple_weekly_cases():
    pytest.importorskip('numba')
    from synthetic.uva_padova.compiled_callback import install,install_fixed_step
    from synthetic.generators.uva_padova import _simulate_task,Tuning
    from simglucose.patient.t1dpatient import T1DPatient
    install();original=T1DPatient.step
    config=Tuning.from_json('docs/synthetic/generator_config_v5.json').to_json()
    config.update(dropouts_per_day=0.,season_meal=.02,season_illness=.15,season_site=.02,season_exercise=.1,season_outdoor_fraction=.5,season_dawn_minutes=10.,season_dawn_gain=.03,season_miss=.02)
    cases=[(0,7),(5,7),(10,7),(15,7),(0,30),(15,30)]
    adaptive={i:_simulate_task((i[0],20262113,i[1],config,'2020-12-25T00:00:00',0))[0] for i in cases}
    previous=None
    try:
        for dt in (.25,.125):
            Stepper=install_fixed_step(dt)
            def step(self,action):
                if not isinstance(self._odesolver,Stepper):self._odesolver=Stepper(self._odesolver)
                return original(self,action)
            T1DPatient.step=step
            current={i:_simulate_task((i[0],20262113,i[1],config,'2020-12-25T00:00:00',0))[0] for i in adaptive}
            for i in adaptive:
                for col in ('CGM','basal','bolus','carbs'):
                    np.testing.assert_allclose(current[i][col].to_numpy(),adaptive[i][col].to_numpy(),rtol=0,atol=.01)
                    if previous is not None:np.testing.assert_allclose(current[i][col].to_numpy(),previous[i][col].to_numpy(),rtol=0,atol=.01)
            previous=current
    finally:T1DPatient.step=original
