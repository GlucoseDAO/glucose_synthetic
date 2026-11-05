"""Retrospective held-week replay; treatments are observed, glucose is not fed back.

This is a physiological diagnostic, not a past-only forecasting evaluation:
the replay conditions on recorded treatments throughout the held-out week.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

from synthetic.py_mgipsim.posterior import clean_json
from synthetic.replay_bg.screen import STEPS, upstream_data


def score(actual, predicted):
    ok=np.isfinite(actual)&np.isfinite(predicted)&(actual>0)
    if ok.sum()==0:
        return {"n":0,"mard":None,"mae":None,"bias":None}
    difference=predicted[ok]-actual[ok]
    return {"n":int(ok.sum()),"mard":float(np.mean(np.abs(difference)/actual[ok])*100),
            "mae":float(np.mean(np.abs(difference))),"bias":float(np.mean(difference))}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=Path('data/output/replay_bg_screen_v2'))
    p.add_argument("--upstream",type=Path,default=Path('data/cache/py_replay_bg'))
    p.add_argument("--real-cache",type=Path,default=Path('data/cache/hovorka_posterior_real_v1.parquet'))
    args=p.parse_args()
    sys.path.insert(0,str(args.upstream.resolve()))
    from py_replay_bg.environment import Environment
    from py_replay_bg.data import ReplayBGData
    from py_replay_bg.model.t1d_model_multi_meal import T1DModelMultiMeal
    result=json.loads((args.run/'result.json').read_text(encoding='utf8'))
    cached=pl.read_parquet(args.real_cache)
    people={part['id'][0]:part for part in cached.partition_by('id',maintain_order=True)}
    env=Environment(blueprint='multi-meal',save_folder=str(args.run.resolve()),yts=5,plot_mode=False,verbose=False)
    rows=[]
    for fit in result['fit']:
        if 'parameters' not in fit:
            continue
        person=people[fit['person']]
        first=upstream_data(person.slice(0,7*STEPS))
        data=upstream_data(person.slice(0,14*STEPS))
        # Use only the first week's basal to determine the prehistory equilibrium.
        basal_reference=float(first.basal.mean())*1000./70.
        model=T1DModelMultiMeal(data=data,bw=70.,u2ss=basal_reference,environment=env,is_twin=False)
        for name,value in fit['parameters'].items():
            setattr(model.model_parameters,name,value)
        model.model_parameters.kgri=model.model_parameters.kempt
        inputs=ReplayBGData(data=data,model=model,environment=env)
        predicted=model.simulate(inputs,'twinning',None,None)[::5]
        actual=data.glucose.to_numpy()
        available=actual[:7*STEPS][np.isfinite(actual[:7*STEPS])]
        persistence=np.full(7*STEPS,available[-1] if len(available) else np.nan)
        rows.append({'person':fit['person'],
                     'training_week':score(actual[:7*STEPS],predicted[:7*STEPS]),
                     'held_week':score(actual[7*STEPS:],predicted[7*STEPS:]),
                     'held_week_constant_last_training_glucose':score(actual[7*STEPS:],persistence)})
    output={'scope':'Retrospective 14-day open-loop replay of observed treatment histories; fit on week 1, no glucose assimilation in week 2',
            'warning':'Recorded future treatment inputs are used only to assess replay; this is not a past-only forecast metric.',
            'people':len(rows),'per_person':rows,
            'median_training_mard':float(np.median([r['training_week']['mard'] for r in rows])),
            'median_held_week_mard':float(np.median([r['held_week']['mard'] for r in rows])),
            'median_held_week_constant_mard':float(np.median([r['held_week_constant_last_training_glucose']['mard'] for r in rows]))}
    payload=json.dumps(clean_json(output),indent=2,allow_nan=False)
    (args.run/'held_week.json').write_text(payload,encoding='utf8')
    Path('docs/synthetic/REPLAY_BG_HELD_WEEK.json').write_text(payload,encoding='utf8')
    print(json.dumps({k:v for k,v in output.items() if k!='per_person'},indent=2))


if __name__=='__main__':
    main()
