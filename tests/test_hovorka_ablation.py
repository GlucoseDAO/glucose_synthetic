"""Controlled meal challenges must preserve the quantities claimed fixed."""
import numpy as np

from synthetic.hovorka_hybrid.ablation import change_meals
from synthetic.hovorka_hybrid.calibrated import TreatmentProfile, calendar_v2
from synthetic.hovorka_hybrid.model import ClinicalProfile, MMOL_PER_GRAM, STEPS


def inputs(days=5):
    profiles=[ClinicalProfile('A',.7,100.,160.,.6,120.)]
    policies=[TreatmentProfile('A',20.,8.,.8,12.,12,1.5)]
    bank=calendar_v2(profiles,policies,days,42,{'day_log_carb_phi':.4,'day_log_carb_sd':.4})
    noise=np.random.default_rng(8).normal(size=(1,days*STEPS))
    hours=np.zeros(24);hours[12]=1
    pattern={'hour_probabilities':hours.tolist(),'count_probabilities':[0.,0.,0.,0.,0.,1.,0.,0.],'mark_log_sd':.4}
    return profiles,policies,(*bank,noise),[pattern]


def test_timing_changes_only_clock_and_preserves_event_marks():
    p,t,bank,patterns=inputs()
    out=change_meals(bank,p,t,[(0,0)],patterns,91,'timing')
    assert not np.array_equal(out[4],bank[3])
    for after,before in ((out[4],bank[3]),(out[1],bank[1]),(out[2],bank[2])):
        np.testing.assert_allclose(after.reshape(5,STEPS).sum(1),before.reshape(5,STEPS).sum(1))
    np.testing.assert_array_equal(np.sort(out[4][out[4]>0]),np.sort(bank[3][bank[3]>0]))
    np.testing.assert_array_equal(out[5],bank[4])


def test_structure_changes_count_but_preserves_daily_food_and_sensor():
    p,t,bank,patterns=inputs()
    out=change_meals(bank,p,t,[(0,0)],patterns,91,'structure')
    assert np.count_nonzero(out[4])==30
    np.testing.assert_allclose(out[4].reshape(5,STEPS).sum(1),bank[3].reshape(5,STEPS).sum(1))
    np.testing.assert_allclose(out[0].sum()*5/MMOL_PER_GRAM,out[4].sum())
    np.testing.assert_array_equal(out[5],bank[4])
    np.testing.assert_allclose(out[2]/.05,np.round(out[2]/.05),atol=1e-10)


def test_day_local_randomness_preserves_prefix_and_baseline_is_exact():
    p,t,bank,patterns=inputs()
    for mode in ('baseline','timing','structure'):
        out=change_meals(bank,p,t,[(0,0)],patterns,91,mode)
        short=tuple(x[:,:3*STEPS] for x in bank)
        prefix=change_meals(short,p,t,[(0,0)],patterns,91,mode)
        for a,b in zip(prefix,out,strict=True):np.testing.assert_array_equal(a,b[:,:3*STEPS])
    out=change_meals(bank,p,t,[(0,0)],patterns,91,'baseline')
    for a,b in zip((out[0],out[1],out[2],out[4],out[5]),bank,strict=True):np.testing.assert_array_equal(a,b)
