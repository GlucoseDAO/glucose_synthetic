"""Bounded maximum separated-subset analysis of frozen user-capacity experiments."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import polars as pl
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.spatial.distance import cdist
from scipy.sparse import coo_matrix
from synthetic.hovorka_hybrid.screen_v2 import fit_summary, save
from synthetic.hovorka_hybrid.user_capacity import FEATURES
from synthetic.realism import compare
from synthetic.py_mgipsim.posterior import summaries


def maximum_pack(z,parents,floors,eligible,metrics=None,bands=None,tar=None,real_var=None,multiplier=1.25):
    ids=np.flatnonzero(eligible);n=len(ids)
    if not n:return {'selected_indices':[],'count':0,'upper_bound':0,'status':'Empty eligible pool'}
    dist=np.minimum.reduce([cdist(x[ids],x[ids]) for x in z])
    threshold=multiplier*np.maximum(floors[parents[ids,None]],floors[parents[None,ids]])
    left,right=np.where(np.triu(dist<threshold,1));ri=[];ci=[];values=[];upper=[]
    for a,b in zip(left,right,strict=True):
        row=len(upper);ri.extend([row,row]);ci.extend([a,b]);values.extend([1.,1.]);upper.append(1.)
    def majority(good,valid):
        # Strict majority gives a sufficient median-in-band condition (also for even N).
        coefficients=2*(valid&~good).astype(float)-valid.astype(float)
        nz=np.flatnonzero(coefficients);row=len(upper)
        ri.extend([row]*len(nz));ci.extend(nz.tolist());values.extend(coefficients[nz].tolist());upper.append(-1.)
    if bands is not None:
        for cal in range(len(metrics)):
            for band in bands:
                if not band['key']:continue
                v=np.array([metrics[cal][i].get(band['metric'],np.nan) for i in ids],dtype=float);valid=np.isfinite(v)
                majority(v>=band['real_p10'],valid);majority(v<=band['real_p90'],valid)
            v=np.array([metrics[cal][i]['within_daily_sd'] for i in ids]);valid=np.isfinite(v)
            majority((v>=.7*real_var['within_sd'])&(v<=1.3*real_var['within_sd']),valid)
            v=np.std(tar[cal][ids],axis=1,ddof=1);majority(v>=.6*real_var['within_tar_sd'],np.isfinite(v))
    matrix=coo_matrix((values,(ri,ci)),shape=(len(upper),n)).tocsc()
    result=milp(-np.ones(n),integrality=np.ones(n),bounds=Bounds(np.zeros(n),np.ones(n)),
        constraints=LinearConstraint(matrix,np.full(len(upper),-np.inf),np.array(upper)),options={'time_limit':15,'mip_rel_gap':0.0})
    chosen=ids[np.flatnonzero(result.x>.5)].tolist() if result.x is not None else []
    bound=getattr(result,'mip_dual_bound',None)
    return {'selected_indices':chosen,'count':len(chosen),'upper_bound':int(np.floor(-bound+1e-6)) if bound is not None and np.isfinite(bound) else (0 if result.status==2 else None),
        'status':result.message,'eligible':n,'conflict_edges':len(left),'quality_constraints':len(upper)-len(left),'optimal':bool(result.success)}


def analyze(run):
    protocol=json.loads((run/'protocol.json').read_text());defs=json.loads((run/'candidates.json').read_text());selection=json.loads((run/'selection_calendars.json').read_text())
    null=json.loads((run/'food_null.json').read_text());z=np.array([selection['calendar1']['z'],selection['calendar2']['z']],dtype=float);parents=np.array([d['parent'] for d in defs]);ids=np.array([d['pair_index'] for d in defs]);floor=np.array(null['p90_distance']);gap=np.array(selection['parent_gap_ratios'],dtype=float)
    individual=np.array(selection['calendar1']['eligible'])&np.array(selection['calendar2']['eligible']);local=((gap>=1.25)&(gap<=2))|np.array([d['variant']==0 for d in defs]);eligible=individual&local
    real=pl.read_parquet(run/'real_audit.parquet');rm=[summaries(f) for f in real.partition_by('id',maintain_order=True)];bands=compare(rm,rm)[0]
    from synthetic.hovorka_hybrid.screen import variability
    rv=variability(real);metrics=[selection['calendar1']['metrics'],selection['calendar2']['metrics']];tar=np.array([selection['calendar1']['daily_tar'],selection['calendar2']['daily_tar']])
    stages=[]
    for n in protocol['stages']:
        plain=maximum_pack(z,parents,floor,eligible&(ids<n))
        gated=maximum_pack(z,parents,floor,eligible&(ids<n),metrics,bands,tar,rv)
        stages.append({'attempted_prefix':n,'distance_only':plain,'realism_and_variation_constrained':gated})
        print(json.dumps({'stage':n,'distance_max':plain['count'],'distance_upper':plain['upper_bound'],'gated_max':gated['count'],'gated_upper':gated['upper_bound']}),flush=True)
    sensitivity=[]
    for name,f in [('food_median',np.array(null['median_distance'])),('food_p90',floor)]:
        for multiplier in (1.,1.25,1.5):
            distances=np.minimum(np.linalg.norm(z[0]-z[0,:16][parents],axis=1),np.linalg.norm(z[1]-z[1,:16][parents],axis=1))/f[parents]
            loc=((distances>=multiplier)&(distances<=2))|np.array([d['variant']==0 for d in defs])
            pack=maximum_pack(z,parents,f,individual&loc,multiplier=multiplier)
            sensitivity.append({'null':name,'multiplier':multiplier,**pack})
    best=stages[-1]['realism_and_variation_constrained']
    choice=best if best['count'] else stages[-1]['distance_only']
    result={'stages':stages,'sensitivity':sensitivity,'confirm_indices':choice['selected_indices'],'selection_type':'realism_constrained' if best['count'] else 'distance_only_no_realistic_solution',
        'warning':'Integer maximum/bound only within sampled candidates, fixed distance and sufficient median constraints. Not a global physiological capacity ceiling or forecasting-usefulness proof.'}
    save(run/'maximum_packing.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,required=True);args=parser.parse_args();analyze(args.run)


if __name__=='__main__':main()
