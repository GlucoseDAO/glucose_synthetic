"""Fresh-calendar confirmation of an optimized, already frozen capacity subset."""
from __future__ import annotations
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import numpy as np
import polars as pl
from synthetic.hovorka_hybrid.calibrated import TreatmentProfile, constrain_response, make_integrator_v2, policy_array
from synthetic.hovorka_hybrid.life import life_engines
from synthetic.hovorka_hybrid.model import ClinicalProfile, anchor_body, initial_states, insulin_response, STEPS
from synthetic.hovorka_hybrid.population import numerical_mask, record_inputs
from synthetic.hovorka_hybrid.screen import frame_from_result, variability
from synthetic.hovorka_hybrid.screen_v2 import save
from synthetic.hovorka_hybrid.user_capacity import collision_free, coupled_inputs, fingerprint
from synthetic.py_mgipsim.capacity_probe import load_patients, upstream_commit
from synthetic.py_mgipsim.posterior import runtime, summaries
from synthetic.realism import compare, person_metrics


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,required=True);parser.add_argument('--anchor-control',action='store_true');parser.add_argument('--repeat-confirmed',action='store_true');parser.add_argument('--seed',type=int,default=20276413);args=parser.parse_args();run=args.run
    folder=run/(('repeat_anchor_control' if args.anchor_control else 'repeat_confirmation') if args.repeat_confirmed else ('optimized_anchor_control' if args.anchor_control else 'optimized_confirmation'))
    if folder.exists():parser.error('Confirmation output exists')
    source_file=run/('optimized_confirmation/result.json' if args.repeat_confirmed else 'maximum_packing.json')
    source=json.loads(source_file.read_text());protocol=json.loads((run/'protocol.json').read_text());all_defs=json.loads((run/'candidates.json').read_text())
    selected=[d for d in all_defs if d['variant']==0] if args.anchor_control else (source['kept'] if args.repeat_confirmed else [all_defs[i] for i in source['confirm_indices']])
    if not selected:parser.error('No frozen candidate selection')
    base=json.loads(Path('data/output/hovorka_hybrid_v3/manifest.json').read_text());profiles=[ClinicalProfile(**p) for p in base['clinical_profiles']];policies=[TreatmentProfile(**p) for p in base['treatment_profiles']]
    upstream=Path(base['protocol']['settings']['upstream'])
    if upstream_commit(upstream)!=protocol['upstream_commit']:raise ValueError('Upstream changed')
    rt,bodies=runtime(upstream),load_patients(upstream);anchors=protocol['anchors'];pairs=[(s['profile_index'],s['body_index']) for s in anchors]
    pp=[];tt=[];parents=np.array([d['parent'] for d in selected])
    for d in selected:
        j=d['parent'];need=d.get('need_factor',1.)
        p=replace(profiles[j],basal_uh=profiles[j].basal_uh*need)
        anchored,_=anchor_body(rt.model,bodies[anchors[j]['body_index']],p,'candidate')
        patient,_=constrain_response(rt,anchored,d['axes'],f"joint_{d['pair_index']:03}");pp.append(patient)
        tt.append(replace(policies[j],carb_ratio=policies[j].carb_ratio/need,max_correction_u=policies[j].max_correction_u*need))
    folder.mkdir();seed=args.seed
    frozen={'selected':selected,'seed':seed,'selection_type':source.get('selection_type','prior_confirmed_subset'),'source_selection_file':str(source_file),'source_selection_sha256':hashlib.sha256(source_file.read_bytes()).hexdigest(),
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'rule':protocol['confirmation_rule'],'warning':'New confirmation calendar chosen before observing it; no refilling after failures'}
    save(folder/'selection.json',frozen)
    bank=record_inputs(profiles,policies,pairs,37,seed,base['day_fit']);inputs=tuple(x[parents] for x in bank)
    inputs=coupled_inputs(inputs,[d.get('need_factor',1.) for d in selected],[d.get('food_factor',1.) for d in selected])
    engine=make_integrator_v2(life_engines(rt.model.model)[1],track_daily=True);isf,_=insulin_response(rt,pp)
    out=engine(initial_states(rt,pp),np.stack([p.parameters for p in pp]),*inputs,np.array([p.basal_units_per_hour for p in pp]),isf,np.array([profiles[j].target_mgdl for j in parents]),policy_array(tt))
    frame,_=frame_from_result(pp,out[:9],7,seed);frame=frame.with_columns(pl.lit('SIM-Hovorka-v8-confirmation').alias('source_file'));frame.write_parquet(folder/'attempted.parquet')
    real=pl.read_parquet(run/'real_audit.parquet');real_metrics=[summaries(f) for f in real.partition_by('id',maintain_order=True)];rv=variability(real)
    bounds={k:[np.nanmin([x[k] for x in real_metrics]),np.nanmax([x[k] for x in real_metrics])] for k in ('mean_glucose','cv','tbr_70','tar_250','tdd')}
    metrics=[];z=[];eligible=[];numerical=[]
    for i in range(len(pp)):
        g=out[0][i,7*STEPS:];m=person_metrics(g,out[2][i,7*STEPS:]*12,out[3][i,7*STEPS:],out[4][i,7*STEPS:]);m['within_daily_sd']=float(g.reshape(30,STEPS).mean(1).std(ddof=1));metrics.append(m);z.append(fingerprint(m,np.array(protocol['feature_scale'])))
        trace=out[9][:,i,7:];repair=float(trace[0].sum()/(30*STEPS*5*4));invalid=float(trace[1].sum()/(30*STEPS*5));clip=float(trace[2].sum()/(30*STEPS))
        numeric=bool(numerical_mask(repair,invalid,clip)) and bool(numerical_mask(out[5][i],out[6][i],out[7][i]))
        envelope=all(np.isfinite(m[k]) and lo<=m[k]<=hi for k,(lo,hi) in bounds.items());variable=.6*rv['within_sd']<=m['within_daily_sd']<=1.5*rv['within_sd']
        eligible.append(numeric and envelope and variable);numerical.append({'numeric':numeric,'envelope':envelope,'variable':variable,'repair':repair,'invalid':invalid,'clip':clip})
    z=np.array(z);floor=np.array(json.loads((run/'food_null.json').read_text())['p90_distance'])
    no_collision=collision_free(z,parents,floor,list(range(len(pp))));keep=[i for i in no_collision if eligible[i]]
    final_defs=[selected[i] for i in keep];ids=[f"joint_{d['pair_index']:03}" for d in final_defs];final=frame.filter(pl.col('id').is_in(ids));final.write_parquet(folder/'joint_calendar_3.parquet');real.write_parquet(folder/'real_audit.parquet')
    save(folder/'manifest.json',{'selected':final_defs,'protocol':protocol})
    if final_defs:
        rows,_=compare(real_metrics,[metrics[i] for i in keep]);gate=sum(x['key'] and x['inside'] for x in rows)
        # A replay of the selection calendar for shape audits is not needed; use confirmation.
        final.write_parquet(folder/'joint_calendar_1.parquet')
    else:rows=[];gate=0
    result={'selection':frozen,'attempted':len(pp),'individual_pass':int(np.sum(eligible)),'collision_free':len(no_collision),'confirmed_users':len(keep),'clinical_profiles':len(set(parents[keep])),
        'kept_indices':keep,'kept':final_defs,'numerical':numerical,'z':z,'population_gate':gate,'gate_rows':rows,'variability':variability(final) if final_defs else None,
        'nominal_rows':len(keep)*30*STEPS,'warning':'Separated subset of finite candidate search, not independent real patient identities or demonstrated forecast usefulness. Population realism checked again after rejection.'}
    save(folder/'result.json',result);print(json.dumps({k:result[k] for k in ('attempted','individual_pass','collision_free','confirmed_users','clinical_profiles','population_gate','nominal_rows')}))


if __name__=='__main__':main()
