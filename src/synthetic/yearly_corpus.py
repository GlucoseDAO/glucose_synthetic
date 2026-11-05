"""Realism-first intermediate yearly corpora; independent replicas, transparent gaps."""
from __future__ import annotations
import argparse,json,os,time,hashlib
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import polars as pl
import pyarrow.parquet as pq
from synthetic.hovorka_hybrid.screen_v2 import save
from synthetic.py_mgipsim.posterior import summaries
from synthetic.realism import compare

ROOT=Path('data/output/yearly_intermediate_v1')
STATE_BAD=None


def init_worker():
    os.environ['POLARS_MAX_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'


def quality(frame,bad,folder,name,reference):
    bounds={k:(min(x[k] for x in reference),max(x[k] for x in reference)) for k in ('mean_glucose','cv','tbr_70','tar_250','tdd')}
    kept=[];blocks=[]
    for start in range(0,365,30):
        length=min(30,365-start);f=frame.slice(start*288,length*288);m=summaries(f)
        numeric=bool(np.all(bad[1,start:start+length]==0) and bad[0,start:start+length].mean()<=.001 and bad[2,start:start+length].mean()<=.01)
        plausible=all(np.isfinite(m.get(k,np.nan)) and lo<=m[k]<=hi for k,(lo,hi) in bounds.items())
        ok=numeric and plausible and f['CGM'].is_finite().all()
        if ok:kept.append(f)
        blocks.append({'start_day':start,'days':length,'kept':ok,'numerical':numeric,'plausible':plausible,'metrics':m,'repair':float(bad[0,start:start+length].mean()),'clip_or_limit':float(bad[2,start:start+length].mean())})
    out=pl.concat(kept) if kept else frame.head(0)
    folder.mkdir(parents=True,exist_ok=True);out.write_parquet(folder/(name+'.parquet'))
    record={'id':name,'rows':out.height,'retained_days':out.height//288,'blocks':blocks,'metrics':summaries(out) if out.height else {}}
    save(folder/(name+'.json'),record)
    return record


def padova_task(task):
    index,seed,days,config,folder,reference=task
    config=dict(config);fixed=config.pop('_fixed_step',False)
    from synthetic.uva_padova.compiled_callback import install
    install()
    from synthetic.generators.uva_padova import _simulate_task
    from simglucose.patient.t1dpatient import T1DPatient
    global STATE_BAD
    STATE_BAD=np.zeros(days+7)
    original=T1DPatient.step
    if fixed:
        from synthetic.uva_padova.compiled_callback import install_fixed_step
        Stepper=install_fixed_step(.25)
    def tracked(self,action):
        if fixed and not isinstance(self._odesolver,Stepper):self._odesolver=Stepper(self._odesolver)
        original(self,action);d=min(len(STATE_BAD)-1,max(0,int(self.t)//1440))
        x=self.state
        if not np.all(np.isfinite(x)) or np.min(x[[0,1,2,3,4,5,9,10,11,12]])<-.0001:STATE_BAD[d]+=1
    T1DPatient.step=tracked
    try:frame,person=_simulate_task((index,seed,days+7,config,'2020-12-25T00:00:00',0))
    finally:T1DPatient.step=original
    frame=frame.slice(7*288,days*288).select('id','date','CGM','basal','bolus','carbs','source_file').with_columns(pl.lit(f'padova_{seed}_{index:05}').alias('id'),pl.col('date').cast(pl.Datetime('us')))
    person['id']=frame['id'][0]
    if days!=365:return {'frame':frame,'person':person}
    g=frame['CGM'].to_numpy().reshape(365,288)
    bad=np.stack((np.zeros(365),STATE_BAD[7:],((g<=40)|(g>=400)).mean(1)))
    record=quality(frame,bad,Path(folder),person['id'],reference);record['person']=person;record['solver']='RK4 dt=.25 minute' if fixed else 'adaptive dopri5';save(Path(folder)/(person['id']+'.json'),record);return record


@lru_cache(None)
def hovorka_runtime(fraction):
    from numba import njit
    from synthetic.py_mgipsim.posterior import runtime
    from synthetic.py_mgipsim.capacity_probe import load_patients
    from synthetic.hovorka_hybrid.calibrated import make_integrator_v2
    rt=runtime(Path('data/cache/py-mgipsim'));derivative=rt.model.model
    @njit
    def annual(state,t,parameters,forcing):
        day=t/1440-7;m=np.cos(2*np.pi*(day-15)/365)+.2*day/365;a=.15
        p=parameters.copy();gain=np.exp(-.10*a*m);p[:,0]*=gain;p[:,1]*=gain;p[:,8]*=np.exp(.04*a*m);p[:,34]*=np.exp(.04*a*m)
        u=forcing.copy();u[:,0]+=fraction*forcing[:,1];u[:,1]*=1-fraction
        return derivative(state,t,p,u)
    return rt,load_patients(Path('data/cache/py-mgipsim')),make_integrator_v2(annual,track_daily=True)


def hovorka_task(task):
    indices,seed,days,config,folder,reference=task
    from synthetic.hovorka_hybrid.calibrated import TreatmentProfile,constrain_response,policy_array
    from synthetic.hovorka_hybrid.model import ClinicalProfile,anchor_body,initial_states,insulin_response
    from synthetic.hovorka_hybrid.population import record_inputs
    from synthetic.hovorka_hybrid.year_probe import trend_inputs
    from synthetic.hovorka_hybrid.screen import frame_from_result
    from synthetic.py_mgipsim.capacity_probe import upstream_commit
    m=json.loads(Path('data/output/hovorka_hybrid_v3/manifest.json').read_text());rt,bodies,engine=hovorka_runtime(config['fast_fraction'])
    if upstream_commit(Path('data/cache/py-mgipsim'))!=m['protocol']['upstream_commit']:raise ValueError('Upstream changed')
    profiles=[ClinicalProfile(**x) for x in m['clinical_profiles']];policies=[TreatmentProfile(**x) for x in m['treatment_profiles']]
    patients=[];pairs=[]
    for i in indices:
        s=m['selected'][i%len(m['selected'])];j,b=s['profile_index'],s['body_index']
        p,_=anchor_body(rt.model,bodies[b],profiles[j],f'hovorka_{seed}_{i:05}');p,_=constrain_response(rt,p,s['axes']);patients.append(p);pairs.append((j,b))
    bank=trend_inputs(record_inputs(profiles,policies,pairs,days+7,seed+(indices[0]//80)*1009,m['day_fit']),.15)
    isf,_=insulin_response(rt,patients)
    out=engine(initial_states(rt,patients),np.stack([p.parameters for p in patients]),*bank,np.array([p.basal_units_per_hour for p in patients]),isf,np.array([profiles[j].target_mgdl for j,b in pairs]),policy_array([policies[j] for j,b in pairs]))
    frame,_=frame_from_result(patients,out[:9],7,seed);frame=frame.with_columns(pl.lit('SIM-Hovorka-yearly-intermediate').alias('source_file'))
    if days!=365:return {'frame':frame,'person':pairs}
    result=[]
    for k,f in enumerate(frame.partition_by('id',maintain_order=True)):
        trace=out[9][:,k,7:];bad=np.stack((trace[0]/(288*5*4),trace[1],trace[2]/288))
        r=quality(f,bad,Path(folder),f['id'][0],reference);r['parent']=m['selected'][indices[k]%80];save(Path(folder)/(f['id'][0]+'.json'),r);result.append(r)
    return result


def merge(folder,destination):
    paths=sorted(folder.glob('*.parquet'));writer=None
    try:
        for p in paths:
            for batch in pq.ParquetFile(p).iter_batches(batch_size=131072):
                table=__import__('pyarrow').Table.from_batches([batch])
                if writer is None:writer=pq.ParquetWriter(destination,table.schema,compression='zstd')
                writer.write_table(table)
    finally:
        if writer:writer.close()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--model',choices=['hovorka','padova'],required=True);parser.add_argument('--users',type=int,required=True);parser.add_argument('--workers',type=int,default=4);args=parser.parse_args()
    model=args.model;root=ROOT/model;root.mkdir(parents=True,exist_ok=True)
    real=pl.read_parquet('data/output/hovorka_hybrid_v3/real_audit.parquet');reference=[summaries(x.head(30*288)) for x in real.partition_by('id',maintain_order=True)]
    if model=='padova':
        from synthetic.generators.uva_padova import Tuning
        base=Tuning.from_json('docs/synthetic/generator_config_v5.json').to_json();base.update(dropouts_per_day=0.,season_meal=.02,season_illness=.15,season_site=.02,season_exercise=.1,season_outdoor_fraction=.5,season_dawn_minutes=10.,season_dawn_gain=.03,season_miss=.02,season_amplitude=0.)
        configs=[base,{**base,'gut_scale':.65},{**base,'miss_bolus_prob':[.15,.35]}];task_fn=padova_task
    else:configs=[{'fast_fraction':x} for x in (0.,.2,.4)];task_fn=hovorka_task
    save(root/'protocol.json',{'users_per_file_attempted':args.users,'files':2,'days':365,'quality':'Numerical/limit and observed-support filters on continuous 30-day blocks; keep genuine calendar gaps; no seed-distance criterion','configs':configs,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'year_seeds':[20263031,20264033],'note':'Repeated published bodies/clinical profiles allowed; not independent new anatomical users; development realism reference reused'})
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init_worker) as pool:
        pilots=[]
        existing=root/'selected_config.json'
        for ci,config in enumerate([] if existing.exists() else configs):
            metrics=[]
            for days in (30,90):
                tasks=[(i,20262113,days,config,str(root/'pilot'),reference) for i in range(16)] if model=='padova' else [(list(range(i,i+8)),20262113,days,config,str(root/'pilot'),reference) for i in range(0,80,8)]
                for result in pool.map(task_fn,tasks):metrics.extend(summaries(p) for p in result['frame'].partition_by('id',maintain_order=True))
            rows,_=compare(reference,metrics);score=sum(r['key'] and r['inside'] for r in rows);loss=float(np.mean([abs(r['gap_in_real_iqr']) for r in rows if r['key'] and np.isfinite(r['gap_in_real_iqr'])]))
            pilots.append({'config_index':ci,'gate':score,'loss':loss,'rows':rows});save(root/f'pilot_{ci}.json',pilots[-1]);print(json.dumps({'model':model,'pilot':ci,'gate':score,'loss':loss}),flush=True)
        if existing.exists():config=json.loads(existing.read_text())['config']
        else:
            best=min(pilots,key=lambda x:(-x['gate'],x['loss']));config=configs[best['config_index']];save(root/'selected_config.json',{'config':config,'selection':best,'scope':'Best pooled development pilot among three fixed choices; no independent utility claim'})
        if model=='padova':config={**config,'_fixed_step':True}
        for replicate,seed in enumerate((20263031,20264033),1):
            folder=root/f'replica_{replicate}_parts';folder.mkdir(exist_ok=True)
            tasks=[(i,seed,365,config,str(folder),reference) for i in range(args.users)] if model=='padova' else [(list(range(i,min(i+8,args.users))),seed,365,config,str(folder),reference) for i in range(0,args.users,8)]
            tasks=[t for t in tasks if not ((folder/f'{model}_{seed}_{t[0]:05}.json').exists() if model=='padova' else all((folder/f'{model}_{seed}_{i:05}.json').exists() for i in t[0]))]
            futures=[pool.submit(task_fn,t) for t in tasks]
            for k,future in enumerate(as_completed(futures),1):
                future.result();print(json.dumps({'model':model,'replica':replicate,'tasks_done':k,'tasks_total':len(futures)}),flush=True)
            destination=root/f'{model}_year_{replicate}.parquet';merge(folder,destination)
            records=[json.loads(p.read_text()) for p in folder.glob('*.json')];rows=sum(r['rows'] for r in records);survivors=[r for r in records if r['rows']]
            cohort_rows,passed=compare(reference,[{k:(np.nan if v is None else v) for k,v in r['metrics'].items()} for r in survivors]);report={'file':str(destination),'rows':rows,'users':len(survivors),'complete_years':sum(r['retained_days']==365 for r in survivors),'attempted_users':args.users,'retained_days':rows//288,'gate':sum(r['key'] and r['inside'] for r in cohort_rows),'gate_rows':cohort_rows,'sha256':hashlib.sha256(destination.read_bytes()).hexdigest(),'filtered_periods_are_gaps':True,'not_forecast_validated':True}
            save(root/f'{model}_year_{replicate}.json',report);print(json.dumps({k:report[k] for k in ('file','rows','users','complete_years','gate')}),flush=True)


if __name__=='__main__':main()
