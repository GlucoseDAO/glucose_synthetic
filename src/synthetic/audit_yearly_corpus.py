"""Memory-bounded final audit of the four intermediate yearly corpora."""
from pathlib import Path
import argparse,json
import numpy as np
import polars as pl
from synthetic.hovorka_hybrid.screen_v2 import save
from synthetic.hovorka_hybrid.window_audit import complete_day_blocks,prepare,compare as shape_compare
from synthetic.py_mgipsim.posterior import summaries
from synthetic.realism import compare


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--model',required=True);parser.add_argument('--replica',type=int,required=True);args=parser.parse_args()
    root=Path('data/output/yearly_intermediate_v1')/args.model;folder=root/f'replica_{args.replica}_parts';output=root/f'audit_{args.replica}';output.mkdir(exist_ok=True)
    files=sorted(folder.glob('*.json'));records=[json.loads(p.read_text()) for p in files];records=[x for x in records if x['rows']]
    reference_path=Path('data/output/hovorka_hybrid_v3/real_audit.parquet');real=pl.read_parquet(reference_path);reference=[summaries(f.head(30*288)) for f in real.partition_by('id',maintain_order=True)]
    quarter=[]
    for q in range(4):
        metrics=[{k:(np.nan if v is None else v) for k,v in b['metrics'].items()} for r in records for b in r['blocks'] if b['kept'] and min(3,b['start_day']//90)==q]
        rows,_=compare(reference,metrics);quarter.append({'quarter_bin':q+1,'retained_blocks':len(metrics),'gate':sum(x['key'] and x['inside'] for x in rows),'rows':rows})
    rng=np.random.default_rng(42);selected=rng.choice(len(records),min(32,len(records)),replace=False);frames=[];gaps=0;full_years=0;parents=set();clinical=set();within=[];month=[]
    day_rows=[]
    for r in records:
        if 'parent' in r:parents.add(r['parent']['body_template']);clinical.add(r['parent']['clinical_profile'])
        else:parents.add(r['person']['base_name'])
        kept=[b for b in r['blocks'] if b['kept']];month.extend([b['days'] for b in kept]);full_years+=r['retained_days']==365
        f=pl.read_parquet(folder/(r['id']+'.parquet'),columns=['date','CGM'])
        assert f.height==r['rows'] and f['CGM'].is_finite().all()
        if r['retained_days']>=30:
            g=f['CGM'].to_numpy().reshape(-1,288);dm=g.mean(1);tar=(g>250).mean(1)*100
            times=f['date'].to_numpy()[::288].astype('datetime64[D]').astype(int);adjacent=np.diff(times)==1
            lag=float(np.corrcoef(dm[:-1][adjacent],dm[1:][adjacent])[0,1]) if adjacent.sum()>3 else np.nan
            day_rows.append({'mean':float(dm.mean()),'within_sd':float(dm.std(ddof=1)),'tar_sd':float(tar.std(ddof=1)),'lag1':lag})
    for index in selected:
        r=records[index];f=pl.read_parquet(folder/(r['id']+'.parquet'),columns=['id','date','CGM']).sort('date');delta=np.diff(f['date'].to_numpy()).astype('timedelta64[s]').astype(int)
        assert np.all(delta>=300) and np.all(delta%300==0)
        gaps+=int(np.sum(delta>300));blocks=complete_day_blocks(f);chosen=rng.choice(len(blocks),min(12,len(blocks)),replace=False);frames.extend(blocks[i] for i in chosen)
    sample=pl.concat(frames);sample.write_parquet(output/'sampled_people.parquet')
    sampling=prepare(reference_path,output/'sampled_people.parquet',output/'windows',windows_each=4);shape=shape_compare(output/'windows',Path('fixtures/jepa_zoo/encoders/jepa-288/encoder_best.pt'))
    variation={'users_with_at_least_30_days':len(day_rows),'within_daily_mean_sd':float(np.median([x['within_sd'] for x in day_rows])),'within_daily_tar_sd':float(np.median([x['tar_sd'] for x in day_rows])),'between_user_mean_sd':float(np.std([x['mean'] for x in day_rows],ddof=1)),'median_lag1_only_adjacent_days':float(np.nanmedian([x['lag1'] for x in day_rows]))}
    record={'model':args.model,'replica':args.replica,'rows':sum(x['rows'] for x in records),'users':len(records),'complete_years':int(full_years),'retained_day_percentiles':np.percentile([x['retained_days'] for x in records],[0,10,50,90,100]),'body_templates':len(parents),'clinical_contexts':len(clinical) if clinical else None,'quarter_block_checks':quarter,'sampled_people_gap_count':gaps,'sampling':sampling,'shape':shape,'variation':variation,'warning':'Intermediate development corpus; repeated templates and partial yearly coverage are explicit. Shape encoder has overlapping source provenance; no real forecasting benefit established.'}
    save(output/'result.json',record);print(json.dumps({k:record[k] for k in ('model','replica','rows','users','complete_years','body_templates')}));print('quarter gates',[q['gate'] for q in quarter]);print('shape',shape['median_precision_proxy'],shape['median_coverage_proxy'])


if __name__=='__main__':main()
