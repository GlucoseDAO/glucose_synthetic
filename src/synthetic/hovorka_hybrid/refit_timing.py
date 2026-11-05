"""Calibration-only response refit for the fixed-pool timing challenge."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import polars as pl
from synthetic.hovorka_hybrid.ablation import change_meals
from synthetic.hovorka_hybrid.calibrated import TreatmentProfile, constrain_response, make_integrator_v2
from synthetic.hovorka_hybrid.life import fit_life
from synthetic.hovorka_hybrid.model import ClinicalProfile, anchor_body
from synthetic.hovorka_hybrid.population import GRID, balanced_selection, check_stress, execute, fit_batch, numerical_mask, record_inputs
from synthetic.hovorka_hybrid.screen import frame_from_result, variability
from synthetic.hovorka_hybrid.screen_v2 import audit_record, save
from synthetic.py_mgipsim.capacity_probe import load_patients, upstream_commit
from synthetic.py_mgipsim.posterior import runtime, summaries


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous',type=Path,default=Path('data/output/hovorka_hybrid_v3'))
    parser.add_argument('--output',type=Path,default=Path('data/output/hovorka_hybrid_v5_timing_refit'))
    args=parser.parse_args()
    if args.output.exists():parser.error('Choose a new output directory')
    m=json.loads((args.previous/'manifest.json').read_text(encoding='utf-8'))
    p=m['protocol'];proposals=m['selected']
    profiles=[ClinicalProfile(**x) for x in m['clinical_profiles']]
    policies=[TreatmentProfile(**x) for x in m['treatment_profiles']]
    cache=pl.read_parquet('data/cache/hovorka_posterior_real_v1.parquet')
    lookup={f['id'][0]:f.sort('date') for f in cache.partition_by('id',maintain_order=True)}
    calibration=[lookup[i] for i in p['calibration_ids']]
    life=fit_life(calibration,profiles,policies)
    def transform(bank,pairs,seed):
        x=change_meals(bank,profiles,policies,pairs,life['patterns'],seed,'timing')
        return x[0],x[1],x[2],x[4],x[5]
    upstream=Path(p['settings']['upstream'])
    if upstream_commit(upstream)!=p['upstream_commit']:raise ValueError('Upstream changed')
    rt,bodies=runtime(upstream),load_patients(upstream);engine=make_integrator_v2(rt.model.model)
    args.output.mkdir(parents=True)
    frozen={'version':5,'parent':str(args.previous),'calibration_ids':p['calibration_ids'],'audit_ids':p['audit_ids'],
        'calibration_seeds':p['calibration_seeds'],'audit_seeds':[p['settings']['seed']+4109,p['settings']['seed']+7919],
        'grid':GRID,'days':60,'burn':7,'selection':'Same V3 80 proposals; two-calendar feasibility and original V3 objective, equal clinical quota',
        'upstream_commit':p['upstream_commit'],'code_sha256':{f:hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest() for f in ('refit_timing.py','ablation.py','population.py')},
        'scope':'Response refit for timing only; no intake, perception, sensor, policy or gut-route changes; reused development reference'}
    save(args.output/'protocol.json',frozen)
    selections=[]
    for offset in range(0,len(proposals),4):
        group=proposals[offset:offset+4];pairs=[(s['profile_index'],s['body_index']) for s in group]
        batch=fit_batch(rt,engine,bodies,profiles,policies,calibration,m['day_fit'],pairs,offset,p['calibration_seeds'],transform)
        for s,proposal in zip(batch['selections'],group,strict=True):s['pair_index']=proposal['pair_index']
        batch['candidate_pair_index_mapping']={offset+i:s['pair_index'] for i,s in enumerate(group)}
        save(args.output/f'fit_batch_{offset:03}.json',batch);selections.extend(batch['selections'])
        print(f"Timing refit {offset+len(group)}/80; feasible {sum(s['grid'] is not None for s in selections)}",flush=True)
    selected,balance=balanced_selection(selections,16)
    save(args.output/'pool_selection.json',{'selections':selections,'balance':balance})
    if not selected:save(args.output/'result.json',{'balance':balance,'decision':'No balanced pool'});return
    patients=[];pairs=[]
    for s in selected:
        j,b=s['profile_index'],s['body_index'];anchored,_=anchor_body(rt.model,bodies[b],profiles[j],f"joint_{s['pair_index']:03}")
        patient,_=constrain_response(rt,anchored,GRID[s['grid']]);patients.append(patient);pairs.append((j,b))
    valid_stress,stress=check_stress(rt,engine,patients,profiles,policies,pairs)
    manifest={**m,'selected':selected,'protocol':frozen,'balance':balance,'stress':stress}
    save(args.output/'manifest.json',manifest)
    real=pl.read_parquet(args.previous/'real_audit.parquet');real.write_parquet(args.output/'real_audit.parquet')
    reference=[summaries(f) for f in real.partition_by('id',maintain_order=True)]
    records=[];masks=[]
    for c,seed in enumerate(frozen['audit_seeds']):
        bank=transform(record_inputs(profiles,policies,pairs,67,seed,m['day_fit']),pairs,seed)
        out,_=execute(rt,engine,patients,profiles,policies,pairs,bank)
        frame,numerical=frame_from_result(patients,out,7,seed)
        frame=frame.with_columns(pl.lit('SIM-Hovorka-v5-timing-refit').alias('source_file'))
        frame.write_parquet(args.output/f'joint_calendar_{c+1}.parquet')
        record=audit_record(real,frame,numerical,reference,variability(real),p['settings']['seed'])
        save(args.output/f'calendar_{c+1}.json',record);records.append(record);masks.append(numerical_mask(out[5],out[6],out[7]))
        print(json.dumps({'calendar':c+1,'records':len(patients),'gate':record['realism_gate']['metrics_passed'],'numerical':numerical['accepted_people'],'variability':record['variability']}),flush=True)
    both=np.logical_and.reduce(masks)&valid_stress
    save(args.output/'result.json',{'manifest':manifest,'calendars':records,'both_calendars_and_stress_accepted':int(both.sum()),
        'survivor_pair_indices':[s['pair_index'] for s,k in zip(selected,both,strict=True) if k],
        'survivor_profiles':sorted(set(s['clinical_profile'] for s,k in zip(selected,both,strict=True) if k)),
        'decision':'Calibration-only timing refit; no forecasting usefulness established'})


if __name__=='__main__':main()
