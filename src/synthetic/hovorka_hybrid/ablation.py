"""Fixed-V3-pool meal-process challenges; no fitting or audit-based selection."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from synthetic.hovorka_hybrid.calibrated import TreatmentProfile, constrain_response
from synthetic.hovorka_hybrid.life import fit_life, life_engines, execute_life
from synthetic.hovorka_hybrid.model import ClinicalProfile, MMOL_PER_GRAM, STEPS, anchor_body
from synthetic.hovorka_hybrid.population import GRID, numerical_mask, record_inputs
from synthetic.hovorka_hybrid.screen import frame_from_result, variability
from synthetic.hovorka_hybrid.screen_v2 import audit_record, save
from synthetic.py_mgipsim.capacity_probe import load_patients, upstream_commit
from synthetic.py_mgipsim.posterior import runtime, summaries


def event_times(rng, pattern, count):
    """Calibration clock intensity with >=30-minute spacing within each day."""
    times=[]
    for _ in range(count):
        for attempt in range(100):
            hour=rng.choice(24,p=pattern['hour_probabilities'])
            step=min(285,int((hour*60+rng.uniform(0,60))//5))
            if all(abs(step-t)>=6 for t in times):
                break
        else:
            possible=[k for k in range(286) if all(abs(k-t)>=6 for t in times)]
            step=int(rng.choice(possible))
        times.append(step)
    return sorted(times)


def change_meals(bank, profiles, policies, pairs, patterns, seed, mode):
    """Preserve each record's V3 daily food budget and exact sensor stream.

    Timing-only also preserves each meal mass, logging decision and dose amount.
    Structure changes count/partition/timing, retaining V3 dosing/logging laws.
    Independent day-local streams prevent event counts from changing later days.
    """
    slow,logged,doses,actual,noise=bank
    if mode=='baseline':
        return slow,logged,doses,actual,actual,noise
    physical=np.zeros_like(actual);reported=np.zeros_like(actual);planned=np.zeros_like(actual)
    for i,(j,b) in enumerate(pairs):
        pattern=patterns[j]
        for day in range(actual.shape[1]//STEPS):
            start=day*STEPS
            old=np.flatnonzero(actual[i,start:start+STEPS]>0)+start
            rng=np.random.default_rng(np.random.SeedSequence([seed,j,b,day,817]))
            count=len(old) if mode=='timing' else int(rng.choice(np.arange(1,9),p=pattern['count_probabilities']))
            times=np.array(event_times(rng,pattern,count))+start
            if mode=='timing':
                for source,target in zip(old,times,strict=True):
                    physical[i,target]+=actual[i,source]
                    reported[i,target]+=logged[i,source]
                    # Original V3 events are separated by hours; planned doses
                    # occur within 60 minutes. Do not move beyond-horizon doses back.
                    for k in range(source,min(source+13,actual.shape[1])):
                        dest=target+k-source
                        if dest<actual.shape[1]:planned[i,dest]+=doses[i,k]
            elif mode=='structure':
                shares=rng.lognormal(0,pattern['mark_log_sd'],count);shares/=shares.sum()
                total=actual[i,start:start+STEPS].sum()
                p,policy=profiles[j],policies[j]
                for k,share in zip(times,shares,strict=True):
                    grams=total*share;physical[i,k]+=grams
                    log_draw,miss_draw=rng.random(2)
                    delay=int(np.clip(round(rng.normal(5,15)/5),0,12))
                    error=rng.lognormal(-.5*.15**2,.15)
                    if log_draw<p.logging_probability:reported[i,k]+=grams
                    if miss_draw>=.12 and k+delay<actual.shape[1]:
                        planned[i,k+delay]+=round(grams/policy.carb_ratio*error/policy.quantum_u)*policy.quantum_u
            else:
                raise ValueError(mode)
    rate=physical.copy();rate[:,1:]+=physical[:,:-1];rate[:,2:]+=physical[:,:-2]
    rate*=MMOL_PER_GRAM/15
    return rate,reported,planned,physical,physical,noise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous',type=Path,default=Path('data/output/hovorka_hybrid_v3'))
    parser.add_argument('--output',type=Path,default=Path('data/output/hovorka_hybrid_v5_ablation'))
    args=parser.parse_args()
    if args.output.exists():parser.error('Choose a new output directory')
    original=json.loads((args.previous/'result.json').read_text(encoding='utf-8'))
    m=original['manifest'];protocol=m['protocol'];selected=m['selected']
    profiles=[ClinicalProfile(**p) for p in m['clinical_profiles']]
    policies=[TreatmentProfile(**p) for p in m['treatment_profiles']]
    upstream=Path(protocol['settings']['upstream'])
    if upstream_commit(upstream)!=protocol['upstream_commit']:raise ValueError('Upstream changed')
    rt,bodies=runtime(upstream),load_patients(upstream)
    patients=[];pairs=[]
    for s in selected:
        j,b=s['profile_index'],s['body_index']
        anchored,_=anchor_body(rt.model,bodies[b],profiles[j],f"joint_{s['pair_index']:03}")
        patient,_=constrain_response(rt,anchored,GRID[s['grid']])
        patients.append(patient);pairs.append((j,b))
    cache=pl.read_parquet('data/cache/hovorka_posterior_real_v1.parquet')
    lookup={f['id'][0]:f.sort('date') for f in cache.partition_by('id',maintain_order=True)}
    calibration=[lookup[i] for i in protocol['calibration_ids']]
    life=fit_life(calibration,profiles,policies)
    real=pl.read_parquet(args.previous/'real_audit.parquet')
    real_var=variability(real);reference=[summaries(f) for f in real.partition_by('id',maintain_order=True)]
    args.output.mkdir(parents=True)
    seeds=[protocol['settings']['seed']+4109,protocol['settings']['seed']+7919]
    frozen={'version':5,'selected':selected,'calendar_seeds':seeds,'source_manifest_sha256':hashlib.sha256((args.previous/'manifest.json').read_bytes()).hexdigest(),
        'source_code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'arms':['baseline','timing','structure'],'days':60,'burn':7,
        'fixed':'All 80 V3 selected pairings, response axes, policies, daily food budgets, recording probabilities, sensor streams; no refitting or rejection',
        'interpretation':'Mechanism challenge at fixed V3 parameters, not calibrated new-model qualification',
        'calibration_ids':protocol['calibration_ids'],'audit_ids':protocol['audit_ids'],'upstream_commit':upstream_commit(upstream)}
    save(args.output/'protocol.json',frozen)
    engines,_=life_engines(rt.model.model)
    pp=[profiles[j] for j,b in pairs];tt=[policies[j] for j,b in pairs]
    results={}
    for mode in frozen['arms']:
        folder=args.output/mode;folder.mkdir()
        save(folder/'manifest.json',{'selected':selected,'protocol':frozen})
        real.write_parquet(folder/'real_audit.parquet')
        records=[];masks=[]
        for c,seed in enumerate(seeds):
            base=record_inputs(profiles,policies,pairs,67,seed,m['day_fit'])
            bank=change_meals(base,profiles,policies,pairs,life['patterns'],seed,mode)
            np.testing.assert_allclose(bank[4].reshape(len(pairs),67,STEPS).sum(2),base[3].reshape(len(pairs),67,STEPS).sum(2),atol=1e-9)
            np.testing.assert_array_equal(bank[5],base[4])
            out,challenge=execute_life(rt,engines,patients,pp,tt,[0.]*len(pairs),[1.]*len(pairs),bank)
            frame,numerical=frame_from_result(patients,out,7,seed)
            frame=frame.with_columns(pl.lit('SIM-Hovorka-v5-'+mode).alias('source_file'))
            frame.write_parquet(folder/f'joint_calendar_{c+1}.parquet')
            record=audit_record(real,frame,numerical,reference,real_var,protocol['settings']['seed'])
            records.append(record);masks.append(numerical_mask(out[5],out[6],out[7]))
            save(folder/f'calendar_{c+1}.json',record)
            if mode=='baseline':
                previous=pl.read_parquet(args.previous/f'joint_calendar_{c+1}.parquet')
                for col in ('CGM','carbs','basal','bolus'):
                    np.testing.assert_allclose(frame[col].to_numpy(),previous[col].to_numpy(),atol=1e-10,rtol=0)
            print(json.dumps({'arm':mode,'calendar':c+1,'gate':record['realism_gate']['metrics_passed'],'numerical':numerical['accepted_people'],'variability':record['variability']}),flush=True)
        both=np.logical_and.reduce(masks)
        results[mode]={'calendars':records,'both_calendar_survivors':int(both.sum()),
            'survivor_pair_indices':[s['pair_index'] for s,k in zip(selected,both,strict=True) if k],
            'survivor_profiles':sorted(set(s['clinical_profile'] for s,k in zip(selected,both,strict=True) if k))}
        save(folder/'result.json',results[mode])
    save(args.output/'result.json',{'protocol':frozen,'arms':results,'real_variability':real_var,'decision':'No automatic promotion; same reused development reference'})


if __name__=='__main__':main()
