"""Calibration-only multi-lag diagnostics; sensor/physiology split is a hypothesis."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import nnls
from scipy.signal import lfilter

from synthetic.hovorka_hybrid.calibrated import TreatmentProfile, constrain_response, make_integrator_v2
from synthetic.hovorka_hybrid.life import life_engines, execute_life
from synthetic.hovorka_hybrid.model import ClinicalProfile, STEPS, anchor_body
from synthetic.hovorka_hybrid.population import GRID, execute, numerical_mask, record_inputs
from synthetic.hovorka_hybrid.screen import frame_from_result, variability
from synthetic.hovorka_hybrid.screen_v2 import audit_record, save
from synthetic.py_mgipsim.capacity_probe import load_patients, upstream_commit
from synthetic.py_mgipsim.posterior import runtime, summaries

LAGS=np.array([1,2,3,4,5,6,9,12])


def lag_curve(frame):
    """Mean squared increments; no filling or increments across missing intervals."""
    f=frame.sort('date');g=f['CGM'].to_numpy()
    times=f['date'].to_numpy().astype('datetime64[s]').astype(np.int64)
    out=[];counts=[]
    for k in LAGS:
        valid=np.isfinite(g[k:])&np.isfinite(g[:-k])&(times[k:]-times[:-k]==300*k)
        out.append(float(np.mean((g[k:][valid]-g[:-k][valid])**2)) if valid.any() else np.nan)
        counts.append(int(valid.sum()))
    return {'msd':out,'pairs':counts}


def fit_decomposition(curve, integrated=True):
    """Fit local signal and AR(1) noise by a declared finite grid and NNLS.

    Signal hypothesis: integral of a stationary OU slope, with increment variance
    2*v*tau*(k-tau*(1-exp(-k/tau))). Alternative: constant random local slope v*k².
    Sensor increment variance is 2*sigma²*(1-phi**k). Time unit is five minutes.
    Only lags 1..6 enter fitting; 9 and 12 are extrapolation diagnostics.
    """
    y=np.asarray(curve,dtype=float)
    if y.shape!=(len(LAGS),) or not np.all(np.isfinite(y)) or np.any(y<=0):
        raise ValueError('Need positive finite multi-lag curve')
    fits=[]
    for tau in (np.geomspace(.3,30,65) if integrated else [0.]):
        signal=2*tau*(LAGS-tau*(1-np.exp(-LAGS/tau))) if integrated else LAGS**2
        for phi in np.linspace(0,.98,50):
            x=np.column_stack((signal,2*(1-phi**LAGS)))
            co,error=nnls(x[:6]/y[:6,None],np.ones(6))
            predicted=x@co
            fits.append({'relative_l2_fit_error':float(error),'slope_tau_steps':float(tau),
                'sensor_phi':float(phi),'sensor_sd':float(np.sqrt(co[1])),
                'slope_sd_per_step':float(np.sqrt(co[0])),'predicted_msd':predicted.tolist()})
    best=min(fits,key=lambda x:x['relative_l2_fit_error'])
    near=[f for f in fits if f['relative_l2_fit_error']<=best['relative_l2_fit_error']+.01]
    return {'best':best,'near_fit_tolerance_absolute_l2':.01,'near_fit_count':len(near),
        'near_sensor_sd_range':[min(f['sensor_sd'] for f in near),max(f['sensor_sd'] for f in near)],
        'near_sensor_phi_range':[min(f['sensor_phi'] for f in near),max(f['sensor_phi'] for f in near)],
        'warning':'Conditional local decomposition, not identified sensor error or validated latent physiology'}


def refilter_noise(noise,sd,phi):
    """Same standardized innovations as V3, stationary initialization, causal AR."""
    if sd<0 or not 0<=phi<1:raise ValueError('Invalid AR parameters')
    n=np.asarray(noise)
    z=lfilter([1.,-.85],[1.],n,axis=-1)/(5*np.sqrt(1-.85**2))
    z[...,0]=n[...,0]/5
    innovations=z*sd*np.sqrt(1-phi**2)
    innovations[...,0]=z[...,0]*sd
    return lfilter([1.],[1.,-phi],innovations,axis=-1)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous',type=Path,default=Path('data/output/hovorka_hybrid_v3'))
    parser.add_argument('--output',type=Path,default=Path('data/output/hovorka_hybrid_v6_observation'))
    parser.add_argument('--fast-route',action='store_true',help='Test existing 40% fast gut route instead of sensor refiltering; retain V3 noise')
    args=parser.parse_args()
    if args.output.exists():parser.error('Choose a new output directory')
    m=json.loads((args.previous/'manifest.json').read_text(encoding='utf-8'));p=m['protocol']
    cache=pl.read_parquet('data/cache/hovorka_posterior_real_v1.parquet')
    lookup={f['id'][0]:f.sort('date') for f in cache.partition_by('id',maintain_order=True)}
    curves={}
    for label,start,end in (('fit_week',0,7),('validation_week',7,14)):
        individual=[lag_curve(lookup[uid].slice(start*STEPS,(end-start)*STEPS)) for uid in p['calibration_ids']]
        pooled=np.median([x['msd'] for x in individual],axis=0)
        curves[label]={'individual':individual,'median_msd':pooled.tolist(),
            'integrated_slope':fit_decomposition(pooled),'constant_slope':fit_decomposition(pooled,False)}
    candidate=curves['fit_week']['integrated_slope']['best']
    args.output.mkdir(parents=True)
    save(args.output/'calibration.json',curves)
    frozen={'version':6,'selected':m['selected'],'calibration_ids':p['calibration_ids'],
        'audit_ids':p['audit_ids'],'sensor_candidate':candidate,'lags_minutes':(5*LAGS).tolist(),
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'seed_rule':'Same standardized V3 innovations, with stationary causal AR refiltering',
        'decision_rule':'Sensitivity test only; unstable decomposition cannot qualify a sensor replacement even if broad medians pass',
        'fitting_scope':'First seven days of 16 calibration people, lags 5..30 minutes; second week and lags 45/60 are diagnostics; no audit fitting',
        'arms':['baseline','fast_route' if args.fast_route else 'sensor_sensitivity'],'days':60,'burn':7,
        'fast_route_fraction':.4 if args.fast_route else 0.}
    save(args.output/'protocol.json',frozen)
    profiles=[ClinicalProfile(**x) for x in m['clinical_profiles']]
    policies=[TreatmentProfile(**x) for x in m['treatment_profiles']]
    upstream=Path(p['settings']['upstream'])
    if upstream_commit(upstream)!=p['upstream_commit']:raise ValueError('Upstream changed')
    rt,bodies=runtime(upstream),load_patients(upstream);engine=make_integrator_v2(rt.model.model)
    engines=life_engines(rt.model.model)[0] if args.fast_route else None
    patients=[];pairs=[]
    for s in m['selected']:
        j,b=s['profile_index'],s['body_index'];anchored,_=anchor_body(rt.model,bodies[b],profiles[j],f"joint_{s['pair_index']:03}")
        patient,_=constrain_response(rt,anchored,GRID[s['grid']]);patients.append(patient);pairs.append((j,b))
    real=pl.read_parquet(args.previous/'real_audit.parquet');reference=[summaries(f) for f in real.partition_by('id',maintain_order=True)]
    real_curves=[lag_curve(f) for f in real.partition_by('id',maintain_order=True)]
    result={'calibration':curves,'protocol':frozen,'real_median_msd':np.median([x['msd'] for x in real_curves],axis=0),'arms':{}}
    for arm in frozen['arms']:
        folder=args.output/arm;folder.mkdir();real.write_parquet(folder/'real_audit.parquet')
        save(folder/'manifest.json',{'selected':m['selected'],'protocol':frozen})
        records=[];masks=[]
        for c,seed in enumerate((p['settings']['seed']+4109,p['settings']['seed']+7919)):
            bank=record_inputs(profiles,policies,pairs,67,seed,m['day_fit'])
            if arm=='sensor_sensitivity':bank=(*bank[:4],refilter_noise(bank[4],candidate['sensor_sd'],candidate['sensor_phi']))
            if arm=='fast_route':
                out,_=execute_life(rt,engines,patients,[profiles[j] for j,b in pairs],
                    [policies[j] for j,b in pairs],[.4]*len(pairs),[1.]*len(pairs),
                    (bank[0],bank[1],bank[2],bank[3],bank[3],bank[4]))
            else:
                out,_=execute(rt,engine,patients,profiles,policies,pairs,bank)
            frame,numerical=frame_from_result(patients,out,7,seed)
            frame=frame.with_columns(pl.lit('SIM-Hovorka-v6-'+arm).alias('source_file'))
            frame.write_parquet(folder/f'joint_calendar_{c+1}.parquet')
            record=audit_record(real,frame,numerical,reference,variability(real),p['settings']['seed'])
            record['multi_lag']={}
            for label,arrays in (('observed',out[0]),('clean',out[1])):
                v=[lag_curve(pl.DataFrame({'date':np.datetime64('2021-01-01','us')+np.arange(60*STEPS)*np.timedelta64(5,'m'),'CGM':g[7*STEPS:]}))['msd'] for g in arrays]
                record['multi_lag'][label+'_median_msd']=np.median(v,axis=0)
            np.savez_compressed(folder/f'latent_calendar_{c+1}.npz',clean=out[1][:,7*STEPS:],noise=bank[4][:,7*STEPS:])
            if arm=='baseline':
                old=pl.read_parquet(args.previous/f'joint_calendar_{c+1}.parquet')
                for col in ('CGM','carbs','basal','bolus'):np.testing.assert_allclose(frame[col].to_numpy(),old[col].to_numpy(),atol=1e-10,rtol=0)
            save(folder/f'calendar_{c+1}.json',record);records.append(record);masks.append(numerical_mask(out[5],out[6],out[7]))
            print(json.dumps({'arm':arm,'calendar':c+1,'gate':record['realism_gate']['metrics_passed'],'numeric':numerical['accepted_people'],'observed_msd':np.asarray(record['multi_lag']['observed_median_msd']).round(1).tolist(),'clean_msd':np.asarray(record['multi_lag']['clean_median_msd']).round(1).tolist()}),flush=True)
        both=np.logical_and.reduce(masks)
        result['arms'][arm]={'calendars':records,'both_calendar_survivors':int(both.sum()),
            'survivor_profiles':sorted(set(s['clinical_profile'] for s,k in zip(m['selected'],both,strict=True) if k))}
        save(folder/'result.json',result['arms'][arm])
    save(args.output/'result.json',result)


if __name__=='__main__':main()
