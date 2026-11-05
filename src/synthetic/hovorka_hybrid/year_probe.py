"""Four fixed configurations, short preflights, then continuous 365-day trends."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from synthetic.hovorka_hybrid.calibrated import TreatmentProfile, constrain_response, make_integrator_v2, policy_array
from synthetic.hovorka_hybrid.model import ClinicalProfile, STEPS, MMOL_PER_GRAM, anchor_body, initial_states, insulin_response
from synthetic.hovorka_hybrid.population import GRID, numerical_mask, record_inputs
from synthetic.hovorka_hybrid.screen import frame_from_result, variability
from synthetic.hovorka_hybrid.screen_v2 import save
from synthetic.py_mgipsim.capacity_probe import load_patients, upstream_commit
from synthetic.py_mgipsim.posterior import runtime, summaries
from synthetic.realism import compare
from synthetic.uva_padova.long_stay_probe import day_frame, _energy


def climate(day):
    """Shared Jan-15 peak and a small secular component; never horizon-recentered."""
    return np.cos(2*np.pi*(np.asarray(day)-15)/365)+.2*np.asarray(day)/365


def annual_derivative(derivative):
    from numba import njit
    @njit
    def wrapped(state,t,parameters,forcing):
        day=t/1440-7
        meta=np.cos(2*np.pi*(day-15)/365)+.2*day/365
        p=parameters[:,:35].copy()
        a=parameters[:,35]
        gain=np.exp(-.10*a*meta)
        p[:,0]*=gain;p[:,1]*=gain
        gut=np.exp(.04*a*meta)
        p[:,8]*=gut;p[:,34]*=gut
        u=forcing.copy();u[:,0]+=.4*forcing[:,1];u[:,1]*=.6
        return derivative(state,t,p,u)
    return wrapped


def trend_inputs(bank,amplitude):
    slow,logged,doses,actual,noise=bank
    if amplitude==0:return bank
    physical=np.zeros_like(actual);reported=np.zeros_like(logged);planned=np.zeros_like(doses)
    for d in range(actual.shape[1]//STEPS):
        start=d*STEPS;meta=float(climate(d-7+.5))
        scale=np.exp(.06*amplitude*meta);shift=int(round(15*amplitude*meta/5))
        for src in range(start,start+STEPS):
            dest=int(np.clip(src+shift,start,start+STEPS-1))
            physical[:,dest]+=actual[:,src]*scale
            reported[:,dest]+=logged[:,src]*scale
            planned[:,dest]+=doses[:,src]*scale
    # Restore the existing pump's dose quantum after scaling; no horizon-dependent normalization.
    planned=np.round(planned/.05)*.05
    rate=physical.copy();rate[:,1:]+=physical[:,:-1];rate[:,2:]+=physical[:,:-2]
    rate*=MMOL_PER_GRAM/15
    return rate,reported,planned,physical,noise


def fixed_four(manifest,fast_result,prospective):
    masks=[numerical_mask(c['numerical']['repair_fraction_per_person'],c['numerical']['invalid_step_fraction_per_person'],c['numerical']['sensor_clipped_fraction_per_person']) for c in fast_result['arms']['fast_route']['calendars']]
    valid=np.logical_and.reduce(masks)
    q=prospective['numerical'];third=numerical_mask(q['repair_fraction_per_person'],q['invalid_step_fraction_per_person'],q['sensor_clipped_fraction_per_person'])
    third_ids={s['pair_index'] for s,k in zip(prospective['selection']['selected'],third,strict=True) if k}
    eligible=[s for s,k in zip(manifest['selected'],valid,strict=True) if k and s['pair_index'] in third_ids]
    groups={}
    for s in eligible:groups.setdefault(s['profile_index'],[]).append(s)
    order=sorted(groups,key=lambda j:manifest['treatment_profiles'][j]['bolus_day']+24*manifest['clinical_profiles'][j]['basal_uh'])
    chosen=[];bodies=set()
    for rank in (.125,.375,.625,.875):
        j=order[min(len(order)-1,int(rank*len(order)))]
        candidates=sorted(groups[j],key=lambda s:(s['body_index'] in bodies,s['objective'],s['pair_index']))
        chosen.append(candidates[0]);bodies.add(candidates[0]['body_index'])
    if len({s['profile_index'] for s in chosen})!=4 or len(bodies)!=4:raise ValueError('Need four distinct clinical profiles and bodies')
    return chosen


def diagnostic(real_metrics,frame,daily,real_var):
    rows,passed=compare(real_metrics,[summaries(f) for f in frame.partition_by('id',maintain_order=True)])
    v=variability(frame)
    return {'rows':frame.height,'gate':sum(x['key'] and x['inside'] for x in rows),'gate_rows':rows,
        'variability':v,'within_ratio':v['within_sd']/real_var['within_sd'],
        'numeric_mask':numerical_mask(daily[0].sum(1)/(daily.shape[2]*STEPS*5*4),daily[1].sum(1)/(daily.shape[2]*STEPS*5),daily[2].sum(1)/(daily.shape[2]*STEPS)).tolist()}


def local_novelty(frame,amplitude,seed):
    rng=np.random.default_rng(seed);records=[]
    for part in day_frame(frame).partition_by('id',maintain_order=True):
        x=part.select('mean_g','tbr70','tar250').to_numpy()
        m=amplitude*climate(np.arange(len(x))+.5)
        design=np.column_stack((np.ones(len(x)),m,m*m))
        residual=x-design@np.linalg.lstsq(design,x,rcond=None)[0]
        for kind,data in (('raw',x),('trend_residual',residual)):
            for quarter,start in enumerate(range(0,360,90)):
                a=data[start:start+90]
                if len(a)<80:continue
                floor=[]
                for _ in range(128):
                    pick=rng.permutation(len(a));floor.append(_energy(a[pick[:14]],a[pick[14:28]]))
                denominator=max(float(np.median(floor)),1e-8)
                for length in (14,30,45,60):
                    distances=[_energy(a[rng.choice(length,14,replace=False)],a[-14:]) for _ in range(32)]
                    records.append({'id':part['id'][0],'kind':kind,'quarter':quarter+1,'prefix_days':length,
                        'ratio_to_equal_sample_floor':float(np.median(distances)/denominator),
                        'fraction_above_floor_p90':float(np.mean(np.asarray(distances)>np.percentile(floor,90)))})
    return {'records':records,'warning':'Matched 14-vs-14 within-quarter comparisons, raw and after diagnostic trend regression. Repetition heuristic only, no validated useful-day ceiling; residual regression uses full simulated year for analysis, never generation.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('data/output/hovorka_hybrid_v7_year'))
    args=parser.parse_args()
    if args.output.exists():parser.error('Choose a new output directory')
    base=Path('data/output/hovorka_hybrid_v3');m=json.loads((base/'manifest.json').read_text(encoding='utf-8'))
    fast=json.loads(Path('data/output/hovorka_hybrid_v6_fast_route/result.json').read_text(encoding='utf-8'))
    q=json.loads((base/'qualification/result.json').read_text(encoding='utf-8'))
    selected=fixed_four(m,fast,q);profiles=[ClinicalProfile(**x) for x in m['clinical_profiles']];policies=[TreatmentProfile(**x) for x in m['treatment_profiles']]
    upstream=Path(m['protocol']['settings']['upstream'])
    if upstream_commit(upstream)!=m['protocol']['upstream_commit']:raise ValueError('Upstream changed')
    rt,bodies=runtime(upstream),load_patients(upstream);patients=[];pairs=[]
    for s in selected:
        j,b=s['profile_index'],s['body_index'];p,_=anchor_body(rt.model,bodies[b],profiles[j],f"joint_{s['pair_index']:03}")
        p,_=constrain_response(rt,p,GRID[s['grid']]);patients.append(p);pairs.append((j,b))
    args.output.mkdir(parents=True)
    frozen={'version':7,'selected':selected,'phase':'Shared Jan-15 peak; no private seasonal phases','meta':'cos(2*pi*(day-15)/365)+0.2*day/365',
        'couplings':{'peripheral_insulin_gain_log':-.10,'food_budget_log':.06,'meal_clock_minutes':15,'gut_time_log':.04},
        'assumptions':'Exploratory bounded yearly driver, not estimated from the 60-day real cache; no CGM/target offset, no noise change, fixed 40% fast route',
        'preflight_days':[30,90],'preflight_amplitudes':[0.,.5,1.],'preflight_seeds':[20274231,20274913],
        'year_seed':20274231,'selection':'Four distinct previously qualified configurations at clinical TDD rank quartiles; no replacement after preflights',
        'amplitude_rule':'Largest nonzero amplitude with all numerical passes and gate no worse than stationary minus one, within-SD ratio to stationary .75..1.3, absolute cohort mean-G shift <=10 in all short runs. If none, test .25; weakest tested nonzero is a flagged stress run if still unqualified.',
        'rolling_rule':'Complete nonoverlapping 30-day blocks: all four numerical checks, >=8/9 broad medians, within-SD .7..1.3 of real, TAR-SD >=.6 of real; operational screen, not useful-data certification',
        'real_reference':'Same reused 64-person 60-day T1 development reference; no real one-year validation',
        'upstream_commit':m['protocol']['upstream_commit'],'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    save(args.output/'protocol.json',frozen)
    real=pl.read_parquet(base/'real_audit.parquet');real_metrics=[summaries(f) for f in real.partition_by('id',maintain_order=True)];real_var=variability(real)
    engine=make_integrator_v2(annual_derivative(rt.model.model),track_daily=True)
    initial=initial_states(rt,patients);effect,_=insulin_response(rt,patients);parameters=np.stack([p.parameters for p in patients])
    def run(days,amplitude,seed,label):
        bank=trend_inputs(record_inputs(profiles,policies,pairs,days+7,seed,m['day_fit']),amplitude)
        out=engine(initial, np.column_stack((parameters,np.full(4,amplitude))),*bank,
            np.array([p.basal_units_per_hour for p in patients]),effect,np.array([profiles[j].target_mgdl for j,b in pairs]),policy_array([policies[j] for j,b in pairs]))
        frame,num=frame_from_result(patients,out[:9],7,seed);frame=frame.with_columns(pl.lit('SIM-Hovorka-v7-'+label).alias('source_file'))
        daily=out[9][:,:,7:]
        record=diagnostic(real_metrics,frame,daily,real_var);record.update({'days':days,'amplitude':amplitude,'seed':seed,'numerical_including_burn':num})
        save(args.output/(label+'.json'),record)
        print(json.dumps({'run':label,'gate':record['gate'],'numeric':record['numeric_mask'],'within_sd':record['variability']['within_sd']}),flush=True)
        return record,frame,daily,out
    preflights={};banks={}
    for days in frozen['preflight_days']:
        for amp in frozen['preflight_amplitudes']:
            for seed in frozen['preflight_seeds']:
                label=f'preflight_{days}_{amp}_{seed}';rec,_,_,_=run(days,amp,seed,label);preflights[(days,amp,seed)]=rec
    def qualifies(amp):
        for days in frozen['preflight_days']:
            for seed in frozen['preflight_seeds']:
                a=preflights[(days,amp,seed)];b=preflights[(days,0.,seed)]
                mean_a=np.mean([x['synthetic_median'] for x in a['gate_rows'] if x['metric']=='mean_glucose'])
                mean_b=np.mean([x['synthetic_median'] for x in b['gate_rows'] if x['metric']=='mean_glucose'])
                if not all(a['numeric_mask']) or a['gate']<b['gate']-1 or not .75<=a['variability']['within_sd']/b['variability']['within_sd']<=1.3 or abs(mean_a-mean_b)>10:return False
        return True
    choices=[a for a in (.5,1.) if qualifies(a)]
    if not choices:
        for days in frozen['preflight_days']:
            for seed in frozen['preflight_seeds']:
                rec,_,_,_=run(days,.25,seed,f'preflight_{days}_0.25_{seed}');preflights[(days,.25,seed)]=rec
        choices=[.25] if qualifies(.25) else []
    amplitude=max(choices) if choices else .25
    save(args.output/'year_selection.json',{'amplitude':amplitude,'preflight_qualified':bool(choices),'rule':frozen['amplitude_rule']})
    results={}
    for label,amp in (('stationary',0.),('year_trend',amplitude)):
        record,frame,daily,out=run(365,amp,frozen['year_seed'],label)
        frame.write_parquet(args.output/(label+'.parquet'));np.savez_compressed(args.output/(label+'_latent.npz'),clean=out[1][:,7*STEPS:],daily_trace=daily,meta=amp*climate(np.arange(365)+.5))
        blocks=[]
        for start in range(0,336,30):
            block=pl.concat([f.slice(start*STEPS,30*STEPS) for f in frame.partition_by('id',maintain_order=True)])
            d=diagnostic(real_metrics,block,daily[:,:,start:start+30],real_var)
            d['start_day']=start+1;d['end_day']=start+30
            d['operational_pass']=all(d['numeric_mask']) and d['gate']>=8 and .7<=d['within_ratio']<=1.3 and d['variability']['within_tar_sd']>=.6*real_var['within_tar_sd']
            blocks.append(d)
        prefix=0
        for b in blocks:
            if not b['operational_pass']:break
            prefix=b['end_day']
        record.update({'blocks':blocks,'operational_passing_prefix_days':prefix,'local_novelty':local_novelty(frame,amp,20261030)})
        results[label]=record
    save(args.output/'result.json',{'protocol':frozen,'selected_amplitude':amplitude,'preflight_qualified':bool(choices),'real_variability':real_var,'arms':results,
        'warning':'Four fixed synthetic configurations; a computed year, a passing operational span and useful independent training days are different claims'})


if __name__=='__main__':main()
