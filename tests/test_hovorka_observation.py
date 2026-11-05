"""Observation diagnostics must respect time, calibration limits and AR variance."""
import numpy as np
import polars as pl
from scipy.signal import lfilter

from synthetic.hovorka_hybrid.observation import LAGS, fit_decomposition, lag_curve, refilter_noise


def test_variogram_uses_finite_endpoints_and_actual_elapsed_time():
    dates=np.datetime64('2020-01-01','us')+np.arange(20)*np.timedelta64(5,'m')
    g=np.arange(20,dtype=float);g[4]=np.nan
    f=pl.DataFrame({'date':dates,'CGM':g})
    result=lag_curve(f)
    np.testing.assert_allclose(result['msd'],LAGS**2)
    assert result['pairs'][0]==17
    broken=f.with_columns(pl.when(pl.int_range(pl.len())>=10).then(pl.col('date')+pl.duration(minutes=5)).otherwise(pl.col('date')).alias('date'))
    assert lag_curve(broken)['pairs'][0]==16


def test_refilter_preserves_standardized_innovations_and_prefix():
    rng=np.random.default_rng(42);z=rng.normal(size=(3,1000))
    e=z*5*np.sqrt(1-.85**2);e[:,0]=z[:,0]*5
    original=lfilter([1.],[1.,-.85],e,axis=-1)
    np.testing.assert_allclose(refilter_noise(original,5,.85),original,atol=1e-12)
    new=refilter_noise(original,3,.3)
    np.testing.assert_array_equal(refilter_noise(original[:,:500],3,.3),new[:,:500])
    recovered=lfilter([1.,-.3],[1.],new,axis=-1)/(3*np.sqrt(1-.3**2))
    recovered[:,0]=new[:,0]/3
    np.testing.assert_allclose(recovered,z,atol=1e-12)


def test_decomposition_uses_only_fitted_lags_and_predicts_known_curve():
    tau=np.geomspace(.3,30,65)[38];phi=.2
    y=16*2*tau*(LAGS-tau*(1-np.exp(-LAGS/tau)))+9*2*(1-phi**LAGS)
    result=fit_decomposition(y)
    np.testing.assert_allclose(result['best']['predicted_msd'],y,rtol=1e-10)
    changed=y.copy();changed[-2:]*=10
    assert fit_decomposition(changed)['best']==result['best']
    assert result['near_fit_count']>1  # near fits expose, rather than hide, ambiguity
