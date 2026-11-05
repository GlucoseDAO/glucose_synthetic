"""Thirty-day local user packing above a measured food-seed distance floor."""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.spatial.distance import cdist, pdist
from scipy.stats import qmc

from synthetic.hovorka_hybrid.calibrated import TreatmentProfile, constrain_response, make_integrator_v2, policy_array
from synthetic.hovorka_hybrid.life import life_engines
from synthetic.hovorka_hybrid.model import ClinicalProfile, STEPS, anchor_body, initial_states, insulin_response
from synthetic.hovorka_hybrid.population import numerical_mask, record_inputs
from synthetic.hovorka_hybrid.screen import frame_from_result, variability
from synthetic.hovorka_hybrid.screen_v2 import fit_summary, save
from synthetic.py_mgipsim.capacity_probe import load_patients, upstream_commit
from synthetic.py_mgipsim.posterior import runtime, summaries
from synthetic.realism import compare, person_metrics

FEATURES=('mean_glucose','tbr_70','tar_250','mean_abs_step','cv','autocorr_1h','within_daily_sd','tdd')
SCALE_FLOORS=np.array([10.,1.,3.,.3,3.,.05,5.,5.])
LOW=np.log([.125,.4,.4]);HIGH=np.log([1.,1.,1.])


def reflect_axes(axes,offset):
    width=HIGH-LOW;x=(np.log(axes)+offset-LOW)%(2*width)
    return np.exp(LOW+np.where(x<=width,x,2*width-x))


def coordinates(count,seed,dimensions=3):
    points=qmc.Sobol(dimensions,scramble=True,seed=seed).random_base2(int(np.ceil(np.log2(max(count,2)))))
    return np.vstack((np.zeros(dimensions),2*points[:count-1]-1))


def reflect_levels(values,offset,lower,upper):
    lo,hi=np.log(lower),np.log(upper);width=hi-lo
    x=(np.log(values)+offset-lo)%(2*width)
    return np.exp(lo+np.where(x<=width,x,2*width-x))


def coupled_inputs(inputs,need,food):
    """Scale an existing food calendar coherently, keeping its sensor process exact."""
    need=np.asarray(need)[:,None];food=np.asarray(food)[:,None]
    return (inputs[0]*food,inputs[1]*food,np.round(inputs[2]*need*food/.05)*.05,inputs[3]*food,inputs[4])


def fingerprint(metric,scale):
    return np.array([metric.get(k,np.nan) for k in FEATURES])/scale


def packing(z,parents,floor,eligible,order=None,multiplier=1.25):
    """Minimum distance on *each* selection calendar; deterministic greedy lower bound."""
    accepted=[]
    for i in (range(z.shape[1]) if order is None else order):
        if not eligible[i]:continue
        if accepted:
            distances=np.min(np.linalg.norm(z[:,accepted]-z[:,i,None],axis=-1),axis=0)
            threshold=multiplier*np.maximum(floor[parents[accepted]],floor[parents[i]])
            if np.any(distances<threshold):continue
        accepted.append(i)
    return accepted


def collision_free(z,parents,floor,indices,multiplier=1.25):
    """Drop both ends of every fresh-calendar collision; never choose a winner."""
    if not indices:return []
    distance=cdist(z[indices],z[indices]);threshold=multiplier*np.maximum(floor[parents[indices,None]],floor[parents[None,indices]])
    conflict=distance<threshold;np.fill_diagonal(conflict,False)
    return [i for i,bad in zip(indices,conflict.any(axis=1),strict=True) if not bad]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('data/output/hovorka_hybrid_v8_user_capacity'))
    parser.add_argument('--clinical-axes',action='store_true',help='Also vary coherent insulin requirement and habitual intake within calibration support')
    parser.add_argument('--per-parent',type=int,choices=(64,128,256),default=64)
    parser.add_argument('--extend-from',type=Path,default=None,help='Reuse a completed nested prefix, its null study and pilot without retuning')
    args=parser.parse_args()
    if args.output.exists():parser.error('Choose a new output directory')
    base=Path('data/output/hovorka_hybrid_v3');m=json.loads((base/'manifest.json').read_text(encoding='utf-8'))
    fast=json.loads(Path('data/output/hovorka_hybrid_v6_fast_route/result.json').read_text(encoding='utf-8'))['arms']['fast_route']
    valid=np.logical_and.reduce([numerical_mask(c['numerical']['repair_fraction_per_person'],c['numerical']['invalid_step_fraction_per_person'],c['numerical']['sensor_clipped_fraction_per_person']) for c in fast['calendars']])
    anchors=[]
    for j in range(16):
        group=[s for s,k in zip(m['selected'],valid,strict=True) if k and s['profile_index']==j]
        anchors.append(min(group,key=lambda s:(s['objective'],s['pair_index'])))
    profiles=[ClinicalProfile(**p) for p in m['clinical_profiles']];policies=[TreatmentProfile(**p) for p in m['treatment_profiles']]
    cache=pl.read_parquet('data/cache/hovorka_posterior_real_v1.parquet');lookup={f['id'][0]:f.sort('date') for f in cache.partition_by('id',maintain_order=True)}
    calibration=[lookup[uid].head(14*STEPS) for uid in m['protocol']['calibration_ids']]
    real=pl.concat([lookup[uid].head(30*STEPS) for uid in m['protocol']['audit_ids']]);real_metrics=[summaries(f) for f in real.partition_by('id',maintain_order=True)];real_var=variability(real)
    calibration_features=np.array([[fit_summary(f).get(k,np.nan) for k in FEATURES] for f in calibration])
    scale=np.maximum((np.nanpercentile(calibration_features,75,axis=0)-np.nanpercentile(calibration_features,25,axis=0))/1.349,SCALE_FLOORS)
    bounds={k:[float(np.nanmin([r.get(k,np.nan) for r in real_metrics])),float(np.nanmax([r.get(k,np.nan) for r in real_metrics]))] for k in ('mean_glucose','cv','tbr_70','tar_250','tdd')}
    upstream=Path(m['protocol']['settings']['upstream'])
    if upstream_commit(upstream)!=m['protocol']['upstream_commit']:raise ValueError('Upstream changed')
    rt,bodies=runtime(upstream),load_patients(upstream);engine=make_integrator_v2(life_engines(rt.model.model)[1],track_daily=True)
    pairs=[(s['profile_index'],s['body_index']) for s in anchors]
    anchored=[anchor_body(rt.model,bodies[s['body_index']],profiles[s['profile_index']],f'anchor_{j:02}')[0] for j,s in enumerate(anchors)]
    seed_a,seed_b,seed_c=20275801,20275903,20276027
    args.output.mkdir(parents=True)
    protocol={'version':8,'anchors':anchors,'days':30,'burn':7,'features':FEATURES,'feature_scale':scale,
        'food_null_seeds':[20276100+i*97 for i in range(8)],'fixed_noise_seed':20275013,'selection_seeds':[seed_a,seed_b],'confirmation_seed':seed_c,
        'pilot_log_radii':[.08,.16,.32,.48,.72,1.] if args.clinical_axes else [.08,.16,.32,.48],'proposals_per_parent':args.per_parent,'stages':[n for n in (16,64,128,256,512,1024,2048,4096) if n<=16*args.per_parent],
        'distance_rule':'Euclidean scaled 30-day fingerprints. Each pair must clear 1.25 times max(parent food-only null p90) on each selection calendar and fresh confirmation. New local variants must lie 1.25..2 times their parent food-null p90 from their parent on both selection calendars.',
        'radius_rule':'First pilot radius with median min-calendar parent-distance / food-null p90 in 1.25..2, numerical survival >=85%; otherwise radius closest to 1.5, labelled target not met',
        'packing_rule':'Anchor-first then nested Sobol round-robin; deterministic greedy separated subset, not exact sphere-packing maximum',
        'individual_rule':'Scored and burn-inclusive numerical criteria; real 30-day observed min/max envelope for mean/CV/TBR/TAR/TDD; daily-mean SD .6..1.5 times real median on both calendars',
        'confirmation_rule':'No coefficient changes. Drop any numerical/individual failure and both endpoints of any fresh-calendar collision; no winner selection or refill.',
        'realism_rule':'Population 9/9 broad gate, daily-mean and TAR variation, parent-grouped classifier and shape coverage reported separately; separated/numerical count is not useful-user certification',
        'fixed':'40% fast gut route, original sensor, no annual trend. Body/profile pairing unchanged; solve equilibrium EGP for each local response perturbation.',
        'clinical_axes':bool(args.clinical_axes),'clinical_axis_rule':'If enabled, reflect basal requirement and habitual intake within 16-profile calibration support. Re-anchor all insulin gains to scaled basal; scale CIR inversely with need, food and corresponding planned doses coherently. No target or noise offset.',
        'extend_from':str(args.extend_from) if args.extend_from else None,
        'upstream_commit':m['protocol']['upstream_commit'],'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if args.extend_from:
        previous=json.loads((args.extend_from/'protocol.json').read_text())
        for key in ('anchors','feature_scale','clinical_axes','selection_seeds','food_null_seeds','fixed_noise_seed','confirmation_seed'):
            # Scales in the newly constructed protocol have not yet been JSON-normalized.
            if key=='feature_scale':np.testing.assert_array_equal(protocol[key],previous[key])
            elif protocol[key]!=previous[key]:raise ValueError(f'Extension changed {key}')
    save(args.output/'protocol.json',protocol);real.write_parquet(args.output/'real_audit.parquet')
    bank_cache={}
    def bank(seed,food_only=False):
        key=(seed,food_only)
        if key not in bank_cache:
            x=record_inputs(profiles,policies,pairs,37,seed,m['day_fit'])
            if food_only:
                fixed=bank(protocol['fixed_noise_seed'])[-1]
                x=(*x[:4],fixed)
            bank_cache[key]=x
        return bank_cache[key]
    def definitions(radius,count):
        directions=[coordinates(count,20261029+j,5 if args.clinical_axes else 3) for j in range(16)];out=[]
        levels=np.array([[p.basal_uh,p.actual_carbs_day] for p in profiles]);lower=levels.min(0);upper=levels.max(0)
        for v in range(count):
            for j,s in enumerate(anchors):
                axes=reflect_axes(s['axes'],radius*directions[j][v,:3])
                factors=reflect_levels(levels[j],radius*directions[j][v,3:],lower,upper)/levels[j] if args.clinical_axes else np.ones(2)
                out.append({'parent':j,'variant':v,'axes':axes.tolist(),'pair_index':len(out),'clinical_profile':s['clinical_profile'],'anchor_pair_index':s['pair_index'],
                    'need_factor':float(factors[0]),'food_factor':float(factors[1])})
        return out
    def prepare(defs):
        patients=[];accepted=[]
        for d in defs:
            try:
                j=d['parent'];profile=replace(profiles[j],basal_uh=profiles[j].basal_uh*d['need_factor'])
                anchor=anchor_body(rt.model,bodies[anchors[j]['body_index']],profile,'counterfactual')[0] if args.clinical_axes else anchored[j]
                p,info=constrain_response(rt,anchor,d['axes'],f"joint_{d['pair_index']:03}")
                patients.append(p);accepted.append(d)
            except ValueError as e:
                d['constraint_failure']=str(e)
        return patients,accepted
    def simulate(patients,defs,seed,food_only=False,save_frame=False):
        metrics=[];zs=[];masks=[];dailymeans=[];dailytars=[];frames=[];numerical=[]
        parent_bank=bank(seed,food_only)
        for offset in range(0,len(patients),64):
            pp=patients[offset:offset+64];dd=defs[offset:offset+64];parents=np.array([d['parent'] for d in dd]);n=len(pp)
            inputs=tuple(a[parents] for a in parent_bank)
            if args.clinical_axes:inputs=coupled_inputs(inputs,[d['need_factor'] for d in dd],[d['food_factor'] for d in dd])
            treatment=[replace(policies[pairs[d['parent']][0]],carb_ratio=policies[pairs[d['parent']][0]].carb_ratio/d['need_factor'],max_correction_u=policies[pairs[d['parent']][0]].max_correction_u*d['need_factor']) for d in dd]
            isf,_=insulin_response(rt,pp)
            out=engine(initial_states(rt,pp),np.stack([p.parameters for p in pp]),*inputs,
                np.array([p.basal_units_per_hour for p in pp]),isf,np.array([profiles[pairs[j][0]].target_mgdl for j in parents]),policy_array(treatment))
            for i,d in enumerate(dd):
                g=out[0][i,7*STEPS:];b=out[2][i,7*STEPS:];dose=out[3][i,7*STEPS:];food=out[4][i,7*STEPS:]
                metric=person_metrics(g,b*12,dose,food);dm=g.reshape(30,STEPS).mean(1);dt=(g.reshape(30,STEPS)>250).mean(1)*100
                metric['within_daily_sd']=float(np.std(dm,ddof=1))
                trace=out[9][:,i,7:]
                repair=float(trace[0].sum()/(30*STEPS*5*4));invalid=float(trace[1].sum()/(30*STEPS*5));clip=float(trace[2].sum()/(30*STEPS))
                numeric=bool(numerical_mask(repair,invalid,clip)) and bool(numerical_mask(out[5][i],out[6][i],out[7][i]))
                envelope=all(np.isfinite(metric.get(k,np.nan)) and lo<=metric[k]<=hi for k,(lo,hi) in bounds.items())
                variable=.6*real_var['within_sd']<=metric['within_daily_sd']<=1.5*real_var['within_sd']
                metrics.append(metric);zs.append(fingerprint(metric,scale));masks.append(numeric and envelope and variable);dailymeans.append(dm);dailytars.append(dt)
                numerical.append({'numeric':numeric,'envelope':envelope,'variable':variable,'repair':repair,'invalid':invalid,'clip':clip})
            if save_frame:
                f,_=frame_from_result(pp,out[:9],7,seed);frames.append(f.with_columns(pl.lit('SIM-Hovorka-v8-capacity').alias('source_file')))
        return {'metrics':metrics,'z':np.array(zs),'eligible':np.array(masks),'daily_mean':np.array(dailymeans),'daily_tar':np.array(dailytars),'numerical':numerical,'frame':pl.concat(frames) if frames else None}
    roots=definitions(0,1);rootpatients,roots=prepare(roots)
    if args.extend_from:
        null_record=json.loads((args.extend_from/'food_null.json').read_text());save(args.output/'food_null.json',null_record);floors=np.array(null_record['p90_distance'])
        previous_cal=json.loads((args.extend_from/'selection_calendars.json').read_text())
        root_a={'z':np.array(previous_cal['calendar1']['z'][:16],dtype=float)};root_b={'z':np.array(previous_cal['calendar2']['z'][:16],dtype=float)}
        pilot_record=json.loads((args.extend_from/'pilot.json').read_text());chosen=pilot_record['chosen'];targets=[chosen] if pilot_record['target_met'] else [];save(args.output/'pilot.json',pilot_record)
    else:
        null=[]
        for seed in protocol['food_null_seeds']:
            x=simulate(rootpatients,roots,seed,True);null.append(x['z']);print(f'Food-only null {len(null)}/8',flush=True)
        null=np.array(null);floors=np.array([np.percentile(pdist(null[:,j]),90) for j in range(16)])
        median_floor=np.array([np.median(pdist(null[:,j])) for j in range(16)])
        save(args.output/'food_null.json',{'z':null,'p90_distance':floors,'median_distance':median_floor,'seeds':protocol['food_null_seeds'],'fixed_noise_seed':protocol['fixed_noise_seed']})
        root_a=simulate(rootpatients,roots,seed_a);root_b=simulate(rootpatients,roots,seed_b)
        pilot=[]
        for radius in protocol['pilot_log_radii']:
            pp,defs=prepare(definitions(radius,3));xa=simulate(pp,defs,seed_a);xb=simulate(pp,defs,seed_b)
            parents=np.array([d['parent'] for d in defs]);variants=np.array([d['variant'] for d in defs])>0
            distance=np.minimum(np.linalg.norm(xa['z']-root_a['z'][parents],axis=1),np.linalg.norm(xb['z']-root_b['z'][parents],axis=1))/floors[parents]
            row={'radius':radius,'median_parent_gap_ratio':float(np.median(distance[variants])),'individual_pass_fraction':float(np.mean(xa['eligible']&xb['eligible'])),'numerical_fraction':float(np.mean([x['numeric'] and y['numeric'] for x,y in zip(xa['numerical'],xb['numerical'],strict=True)]))}
            pilot.append(row);print(json.dumps({'pilot':row}),flush=True)
        targets=[p for p in pilot if 1.25<=p['median_parent_gap_ratio']<=2 and p['numerical_fraction']>=.85]
        chosen=targets[0] if targets else min(pilot,key=lambda p:abs(p['median_parent_gap_ratio']-1.5))
        save(args.output/'pilot.json',{'runs':pilot,'chosen':chosen,'target_met':bool(targets)})
    radius=chosen['radius']
    pp,defs=prepare(definitions(radius,args.per_parent));parents=np.array([d['parent'] for d in defs]);ids=np.array([d['pair_index'] for d in defs])
    save(args.output/'candidates.json',defs)
    if args.extend_from:
        old_defs=json.loads((args.extend_from/'candidates.json').read_text());assert defs[:len(old_defs)]==old_defs
        def extended(cal,seed):
            old=previous_cal[cal];new=simulate(pp[len(old_defs):],defs[len(old_defs):],seed);combined={}
            combined['metrics']=[{k:(np.nan if v is None else v) for k,v in row.items()} for row in old['metrics']]+new['metrics']
            combined['numerical']=old['numerical']+new['numerical']
            for key in ('z','eligible','daily_mean','daily_tar'):combined[key]=np.concatenate((np.asarray(old[key],dtype=bool if key=='eligible' else float),new[key]))
            combined['frame']=None;return combined
        xa=extended('calendar1',seed_a);print(f'Extended calendar 1 complete: {len(pp)}',flush=True)
        xb=extended('calendar2',seed_b);print(f'Extended calendar 2 complete: {len(pp)}',flush=True)
    else:
        xa=simulate(pp,defs,seed_a);print(f'Pool calendar 1 complete: {len(pp)}',flush=True)
        xb=simulate(pp,defs,seed_b);print(f'Pool calendar 2 complete: {len(pp)}',flush=True)
    z=np.stack((xa['z'],xb['z']));gap=np.minimum(np.linalg.norm(z[0]-root_a['z'][parents],axis=1),np.linalg.norm(z[1]-root_b['z'][parents],axis=1))/floors[parents]
    save(args.output/'selection_calendars.json',{'calendar1':{k:v for k,v in xa.items() if k!='frame'},'calendar2':{k:v for k,v in xb.items() if k!='frame'},'parent_gap_ratios':gap})
    # Upper band prevents counting far-away counterfactuals as the requested small changes.
    local=((gap>=1.25)&(gap<=2))|np.array([d['variant']==0 for d in defs])
    eligible=xa['eligible']&xb['eligible']&np.all(np.isfinite(z),axis=(0,2))&local
    stages=[]
    for count in protocol['stages']:
        mask=eligible&(ids<count);pack=packing(z,parents,floors,mask)
        rows=[]
        for x in (xa,xb):
            gate,_=compare(real_metrics,[x['metrics'][i] for i in pack]) if pack else ([],False)
            rows.append({'gate':sum(r['key'] and r['inside'] for r in gate),'within_sd':float(np.median([x['metrics'][i]['within_daily_sd'] for i in pack])) if pack else None})
        stages.append({'attempted_prefix':count,'constructed':int(np.sum(ids<count)),'individual_and_local_pass':int(mask.sum()),'packed_users':len(pack),'clinical_profiles':len(set(parents[pack])),'calendars':rows})
        print(json.dumps({'stage':stages[-1]}),flush=True)
    pack=packing(z,parents,floors,eligible)
    # Report order sensitivity without selecting the most convenient result.
    order_counts=[]
    for seed in (41,42,43):order_counts.append(len(packing(z,parents,floors,eligible,np.random.default_rng(seed).permutation(len(defs)))))
    save(args.output/'selection.json',{'selected_indices':pack,'selected':[defs[i] for i in pack],'order_sensitivity_counts':order_counts,'stages':stages,'eligible_counts':{'numerical_calendar1':sum(x['numeric'] for x in xa['numerical']),'numerical_calendar2':sum(x['numeric'] for x in xb['numerical']),'individual_both':int((xa['eligible']&xb['eligible']).sum()),'local_band':int(local.sum()),'all':int(eligible.sum())}})
    save(args.output/'selection_calendars.json',{'calendar1':{k:v for k,v in xa.items() if k!='frame'},'calendar2':{k:v for k,v in xb.items() if k!='frame'},'parent_gap_ratios':gap})
    if not pack:save(args.output/'result.json',{'protocol':protocol,'stages':stages,'decision':'No locally distinct individually passing candidates'});return
    selected_pp=[pp[i] for i in pack];selected_defs=[defs[i] for i in pack]
    xc=simulate(selected_pp,selected_defs,seed_c,save_frame=True)
    confirmed_indices=collision_free(xc['z'],parents[pack],floors,list(range(len(pack))))
    confirmed_indices=[i for i in confirmed_indices if xc['eligible'][i]]
    confirmed=[pack[i] for i in confirmed_indices];confirmed_defs=[defs[i] for i in confirmed]
    seed_frame=simulate([pp[i] for i in confirmed],confirmed_defs,seed_a,save_frame=True) if confirmed else None
    final_ids=[f"joint_{d['pair_index']:03}" for d in confirmed_defs]
    final=xc['frame'].filter(pl.col('id').is_in(final_ids))
    final.write_parquet(args.output/'joint_calendar_3.parquet')
    if seed_frame is not None:seed_frame['frame'].write_parquet(args.output/'joint_calendar_1.parquet')
    save(args.output/'manifest.json',{'selected':confirmed_defs,'protocol':protocol})
    final_metrics=[xc['metrics'][i] for i in confirmed_indices]
    rows,passed=compare(real_metrics,final_metrics) if final_metrics else ([],False)
    summary={'protocol':protocol,'radius_selection':chosen,'radius_target_met':bool(targets),'stages':stages,'proposed_users':len(defs),'selection_packed':len(pack),'order_sensitivity_counts':order_counts,
        'confirmation_individual_pass':int(xc['eligible'].sum()),'confirmed_distinct_users':len(confirmed),'clinical_profiles':len(set(parents[confirmed])),
        'lost_clinical_profiles':sorted(set(range(16))-set(parents[confirmed])),'population_gate':sum(r['key'] and r['inside'] for r in rows),'population_gate_rows':rows,
        'variability':variability(final) if final.height else None,'nominal_rows':len(confirmed)*30*STEPS,'train_rows':132772529,
        'confirmation':{'z':xc['z'],'numerical':xc['numerical'],'kept_selected_indices':confirmed_indices,'seed':seed_c},
        'decision':'Separated 30-day behavioral archetypes in a bounded local search, not identified independent patients or demonstrated useful training capacity'}
    save(args.output/'result.json',summary)
    print(json.dumps({k:summary[k] for k in ('proposed_users','selection_packed','confirmed_distinct_users','clinical_profiles','population_gate','nominal_rows')}),flush=True)


if __name__=='__main__':main()
