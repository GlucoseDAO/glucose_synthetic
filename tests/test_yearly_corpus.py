from pathlib import Path
import numpy as np
import polars as pl
from synthetic.yearly_corpus import quality,merge


def test_bad_periods_are_removed_as_calendar_gaps_and_stream_merge_preserves_rows(tmp_path):
    n=365*288;t=np.arange(n);g=140+20*np.sin(2*np.pi*t/288)
    f=pl.DataFrame({'id':['x']*n,'date':np.datetime64('2021-01-01','us')+t*np.timedelta64(5,'m'),'CGM':g,'basal':np.full(n,.05),'bolus':np.zeros(n),'carbs':np.zeros(n),'source_file':['test']*n})
    reference=[dict(mean_glucose=1,cv=0,tbr_70=0,tar_250=0,tdd=0),dict(mean_glucose=400,cv=200,tbr_70=100,tar_250=100,tdd=200)]
    bad=np.zeros((3,365));bad[2,30:60]=.02;bad[1,90]=1
    record=quality(f,bad,tmp_path/'parts','x',reference)
    out=pl.read_parquet(tmp_path/'parts/x.parquet')
    assert record['retained_days']==305 and out.height==305*288
    assert np.sum(np.diff(out['date'].to_numpy()).astype('timedelta64[m]').astype(int)>5)==2
    assert not out.filter((pl.col('date')>=np.datetime64('2021-01-31'))&(pl.col('date')<np.datetime64('2021-03-02'))).height
    merge(tmp_path/'parts',tmp_path/'merged.parquet')
    assert pl.read_parquet(tmp_path/'merged.parquet').equals(out)
    from common.data.metabonet import to_canonical_frame
    canonical=to_canonical_frame(tmp_path/'merged.parquet',holdout_fraction=None,carb_grams=True)
    assert canonical['unique_id'].n_unique()==3
    np.testing.assert_allclose(canonical['basal'].mean(),out['basal'].mean()*12,rtol=1e-6)
    for part in canonical.partition_by('unique_id'):
        assert np.all(np.diff(part.sort('ds')['ds'].to_numpy()).astype('timedelta64[m]').astype(int)==5)
