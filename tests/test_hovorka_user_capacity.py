"""User counts must reject seed-level duplicates and survive fresh-calendar clashes."""
import numpy as np

from synthetic.hovorka_hybrid.user_capacity import coordinates, reflect_axes, packing, collision_free, coupled_inputs, LOW, HIGH
from synthetic.hovorka_hybrid.capacity_analysis import maximum_pack


def test_nested_candidates_preserve_prefix_and_parameter_support():
    a=coordinates(32,42);b=coordinates(64,42)
    np.testing.assert_array_equal(a,b[:32])
    np.testing.assert_array_equal(b,coordinates(256,42)[:64])
    np.testing.assert_array_equal(a[0],np.zeros(3))
    base=np.array([.125,.4,1.])
    np.testing.assert_allclose(reflect_axes(base,np.zeros(3)),base)
    for offset in b*2:
        x=reflect_axes(base,offset)
        assert np.all(x>=np.exp(LOW)-1e-12) and np.all(x<=np.exp(HIGH)+1e-12)
    assert len(np.unique(np.round([reflect_axes(base,x*.48) for x in b],12),axis=0))==64


def test_seed_sized_and_single_calendar_differences_do_not_count_as_users():
    z=np.array([[[0.],[.2],[1.3],[3.]],[[0.],[.2],[.8],[3.]]])
    selected=packing(z,np.zeros(4,dtype=int),np.array([1.]),np.ones(4,dtype=bool))
    assert selected==[0,3]
    assert packing(np.zeros((2,10,8)),np.zeros(10,dtype=int),np.array([1.]),np.ones(10,dtype=bool))==[0]


def test_noisy_parent_cannot_use_a_quieter_parents_threshold():
    z=np.array([[[0.],[2.]],[[0.],[2.]]])
    assert packing(z,np.array([0,1]),np.array([.5,2.]),np.ones(2,dtype=bool))==[0]


def test_confirmation_drops_both_ends_of_collision_without_refilling():
    z=np.array([[0.],[.8],[4.],[8.]])
    assert collision_free(z,np.zeros(4,dtype=int),np.array([1.]),[0,1,2,3])==[2,3]
    assert collision_free(z,np.zeros(4,dtype=int),np.array([1.]),[])==[]


def test_clinical_scaling_keeps_food_and_insulin_coherent_without_sensor_change():
    rng=np.random.default_rng(42)
    inputs=tuple(rng.uniform(1,10,(2,20)) for _ in range(5))
    result=coupled_inputs(inputs,[2.,.5],[1.2,.8])
    np.testing.assert_allclose(result[0],inputs[0]*np.array([1.2,.8])[:,None])
    np.testing.assert_allclose(result[3],inputs[3]*np.array([1.2,.8])[:,None])
    np.testing.assert_array_equal(result[4],inputs[4])
    expected=np.round(inputs[2]*np.array([2.4,.4])[:,None]/.05)*.05
    np.testing.assert_array_equal(result[2],expected)
    np.testing.assert_array_equal(coordinates(32,42,5),coordinates(64,42,5)[:32])
    np.testing.assert_array_equal(coordinates(64,42,5),coordinates(256,42,5)[:64])


def test_integer_packing_finds_more_than_anchor_first_greedy_and_proves_bound():
    # A central point blocks three leaves; the leaves are mutually separated.
    points=np.array([[0.,0.],[1.2,0.],[-.6,1.04],[-.6,-1.04]])
    z=np.stack([points,points]);parents=np.zeros(4,dtype=int);floor=np.array([1.]);eligible=np.ones(4,dtype=bool)
    assert len(packing(z,parents,floor,eligible))==1
    result=maximum_pack(z,parents,floor,eligible)
    assert result['count']==result['upper_bound']==3 and result['optimal']


def test_median_realism_cannot_be_replaced_by_large_distances():
    z=np.stack([np.array([[0.],[5.],[10.]]),np.array([[0.],[5.],[10.]])])
    metrics=[[{'mean_glucose':200.,'within_daily_sd':20.} for _ in range(3)] for _ in range(2)]
    bands=[{'key':True,'metric':'mean_glucose','real_p10':100.,'real_p90':180.}]
    tar=np.tile(np.array([0.,10.]*15),(2,3,1))
    result=maximum_pack(z,np.zeros(3,dtype=int),np.array([1.]),np.ones(3,dtype=bool),metrics,bands,tar,{'within_sd':20.,'within_tar_sd':5.})
    assert result['count']==result['upper_bound']==0
