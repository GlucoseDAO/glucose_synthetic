"""V4 life-process/latent-food experiment; preserves all earlier experiments."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import polars as pl

from synthetic.hovorka_hybrid.calibrated import constrain_response, fit_treatment
from synthetic.hovorka_hybrid.life import adjusted, bank_life, execute_life, fit_life, life_engines
from synthetic.hovorka_hybrid.model import STEPS, anchor_body, fit_profiles
from synthetic.hovorka_hybrid.population import balanced_selection, numerical_mask
from synthetic.hovorka_hybrid.screen import frame_from_result, variability
from synthetic.hovorka_hybrid.screen_v2 import audit_record, fit_loss, fit_summary, save
from synthetic.py_mgipsim.capacity_probe import load_patients, upstream_commit
from synthetic.py_mgipsim.free_living_probe import calendar_separation
from synthetic.py_mgipsim.posterior import runtime, summaries
from synthetic.uva_padova.long_stay_probe import day_frame


def life_summary(frame):
    out = fit_summary(frame)
    carbs = frame["carbs"].fill_null(0).to_numpy()
    positive = carbs[carbs>0]
    g = frame["CGM"].to_numpy()
    d = np.diff(g)
    ok = np.isfinite(d[1:]) & np.isfinite(d[:-1])
    out.update({"recorded_food_events_day":float(len(positive)/(len(carbs)/STEPS)),
        "recorded_food_median":float(np.median(positive)) if len(positive) else np.nan,
        "recorded_food_p90":float(np.percentile(positive,90)) if len(positive) else np.nan,
        "slope_lag1":float(np.corrcoef(d[:-1][ok],d[1:][ok])[0,1]) if ok.sum()>100 and np.std(d[:-1][ok])>0 and np.std(d[1:][ok])>0 else np.nan})
    return out


def life_loss(target,predicted,repair,invalid,clip):
    base = fit_loss(target,predicted,repair,invalid,clip)
    terms = []
    for name,scale in (("recorded_food_events_day",2.),("recorded_food_median",10.),
                       ("recorded_food_p90",20.),("slope_lag1",.2),("autocorr_1h",.15)):
        a,b = target.get(name,np.nan),predicted.get(name,np.nan)
        if np.isfinite(a) and np.isfinite(b):
            z = abs((b-a)/scale)
            terms.append(z*z if z<=2 else 4*z-4)
    return base+.25*float(np.mean(terms)) if terms else base


def candidate_set(rt,bodies,profiles,policies,life,proposals,time_options=None):
    candidates=[]
    for s in proposals:
        j,b=s["profile_index"],s["body_index"]
        times=s["axes"][1:] if s.get("axes") is not None else (1.,1.)
        for h,hypothesis in enumerate(life["food_hypotheses"][j]):
            profile,policy=adjusted(profiles[j],policies[j],hypothesis)
            anchored,_=anchor_body(rt.model,bodies[b],profile,f"joint_{s['pair_index']:03}")
            for insulin_time in (time_options if time_options is not None else (times[0],)):
                for peripheral in (.125,.25,.5,1.):
                    try:
                        patient,info=constrain_response(rt,anchored,(peripheral,insulin_time,times[1]))
                    except ValueError:
                        continue
                    for mix in (0.,.4):
                        candidates.append({"patient":patient,"profile":profile,"policy":policy,
                            "pair_index":s["pair_index"],"profile_index":j,"body_index":b,
                            "hypothesis_index":h,"hypothesis":hypothesis,"mix":mix,
                            "axes":(peripheral,insulin_time,times[1]),"constraint":info,
                            "prior":hypothesis["prior_penalty"]+.05*np.log(peripheral)**2
                            +(.05*np.log(insulin_time)**2 if time_options is not None else 0.)})
    return candidates


def calibration_batch(rt,engines,bodies,profiles,policies,life,day_fit,calibration,proposals,seeds,time_options=None):
    cs=candidate_set(rt,bodies,profiles,policies,life,proposals,time_options)
    if not cs:
        return {"selections":[{**s,"grid":None} for s in proposals],"candidates":[]}
    losses=np.full((len(seeds),len(cs)),np.inf)
    valid=np.zeros_like(losses,dtype=bool)
    rows=[]
    for draw,seed in enumerate(seeds):
        pairs=[(c["profile_index"],c["body_index"]) for c in cs]
        bank=bank_life([c["profile"] for c in cs],[c["policy"] for c in cs],
            [life["patterns"][c["profile_index"]] for c in cs],pairs,21,seed,day_fit,
            [c["hypothesis"]["record_unit_scale"] for c in cs])
        out,_=execute_life(rt,engines,[c["patient"] for c in cs],[c["profile"] for c in cs],
            [c["policy"] for c in cs],[c["mix"] for c in cs],
            [c["hypothesis"]["record_unit_scale"] for c in cs],bank)
        valid[draw]=numerical_mask(out[5],out[6],out[7])
        for k,c in enumerate(cs):
            # Candidate names repeat across latent hypotheses; summarize arrays directly.
            single=tuple(x[k:k+1] for x in out)
            frame,_=frame_from_result([c["patient"]],single,7,seed)
            predicted=life_summary(frame)
            target=life_summary(calibration[c["profile_index"]].head(14*STEPS))
            losses[draw,k]=life_loss(target,predicted,out[5][k],out[6][k],out[7][k])
            rows.append({"candidate":k,"calendar":draw,"loss":losses[draw,k],"feasible":bool(valid[draw,k]),
                "repair":out[5][k],"invalid":out[6][k],"clipping":out[7][k],"predicted":predicted})
    objective=losses.mean(axis=0)+.25*losses.max(axis=0)+np.array([c["prior"] for c in cs])
    objective[~valid.all(axis=0)]=np.inf
    selections=[]
    definitions=[]
    for k,c in enumerate(cs):
        definitions.append({key:value for key,value in c.items() if key not in ("patient","profile","policy")})
    for s in proposals:
        indices=[k for k,c in enumerate(cs) if c["pair_index"]==s["pair_index"] and np.isfinite(objective[k])]
        if not indices:
            selections.append({**s,"grid":None,"feasible_candidates":0})
            continue
        best=min(indices,key=lambda k:objective[k])
        c=cs[best]
        selections.append({**s,"grid":best,"axes":c["axes"],"mix":c["mix"],
            "hypothesis_index":c["hypothesis_index"],"hypothesis":c["hypothesis"],
            "objective":float(objective[best]),"feasible_candidates":len(indices),
            "near_ties_within_0_1":sum(objective[k]<=objective[best]+.1 for k in indices),
            "profile":asdict(c["profile"]),"policy":asdict(c["policy"]),"constraint":c["constraint"]})
    return {"selections":selections,"candidates":definitions,"results":rows}


def build_selected(rt,bodies,profiles,policies,life,selected):
    patients,pp,tt=[] ,[],[]
    for s in selected:
        j,b=s["profile_index"],s["body_index"]
        p,t=adjusted(profiles[j],policies[j],s["hypothesis"])
        anchored,_=anchor_body(rt.model,bodies[b],p,f"joint_{s['pair_index']:03}")
        patient,_=constrain_response(rt,anchored,s["axes"])
        patients.append(patient);pp.append(p);tt.append(t)
    return patients,pp,tt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous",type=Path,default=Path("data/output/hovorka_hybrid_v3"))
    parser.add_argument("--real-cache",type=Path,default=Path("data/cache/hovorka_posterior_real_v1.parquet"))
    parser.add_argument("--output",type=Path,default=Path("data/output/hovorka_hybrid_v4"))
    parser.add_argument("--refine-from",type=Path,default=None,
                        help="Keep feasible prior life fits; refit insulin time only for calibration failures")
    args=parser.parse_args()
    if (args.output/"result.json").exists():parser.error("Completed output exists")
    args.output.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    old=json.loads((args.previous/"manifest.json").read_text(encoding="utf-8"))
    oldpool=json.loads((args.previous/"pool_selection.json").read_text(encoding="utf-8"))["selections"]
    ids=old["protocol"]["calibration_ids"]+old["protocol"]["audit_ids"]
    lookup={f["id"][0]:f.sort("date") for f in pl.read_parquet(args.real_cache).partition_by("id",maintain_order=True)}
    calibration=[lookup[i] for i in ids[:16]]
    profiles,day_fit=fit_profiles(calibration)
    policies,policy_fit=fit_treatment(calibration,profiles)
    life=fit_life(calibration,profiles,policies)
    upstream=Path(old["protocol"]["settings"]["upstream"])
    if upstream_commit(upstream)!=old["protocol"]["upstream_commit"]:raise ValueError("Upstream changed")
    rt,bodies=runtime(upstream),load_patients(upstream)
    engines,_=life_engines(rt.model.model)
    seed=20261029
    digest=hashlib.sha256()
    for path in (Path(__file__),Path(__file__).with_name("life.py"),args.real_cache,args.previous/"pool_selection.json"):
        digest.update(path.read_bytes())
    prior=None
    if args.refine_from is not None:
        prior_file=args.refine_from/"pool_selection.json"
        digest.update(prior_file.read_bytes())
        prior={s["pair_index"]:s for s in json.loads(prior_file.read_text(encoding="utf-8"))["selections"]}
    protocol={"version":4,"seed":seed,"upstream":str(upstream),"upstream_commit":upstream_commit(upstream),
        "code_cache_sha256":digest.hexdigest(),"calibration_ids":ids[:16],"audit_ids":ids[16:],
        "calibration_seeds":[seed+331,seed+947],"fitting_days":14,"sensor_sd":5,
        "retained_time_scales":"V3 pairing-specific values; native values for three previously infeasible pairings",
        "selection":"Hard feasibility on both calendars; robust glucose/treatment/logging/slope discrepancy plus explicit priors",
        "refine_from":str(args.refine_from) if args.refine_from is not None else None,
        "refinement_time_options":[.4,.6,1.] if prior is not None else None,
        "warning":"Recording scale and food budgets are unconfirmed hypotheses; real file unchanged"}
    if (args.output/"protocol.json").exists() and json.loads((args.output/"protocol.json").read_text(encoding="utf-8"))!=protocol:
        raise ValueError("Resume protocol changed")
    save(args.output/"protocol.json",protocol)
    save(args.output/"life_fit.json",life)
    selections=[]
    for offset in range(0,len(oldpool),4):
        path=args.output/f"fit_batch_{offset:03}.json"
        if path.exists():batch=json.loads(path.read_text(encoding="utf-8"))
        else:
            if prior is None:
                batch=calibration_batch(rt,engines,bodies,profiles,policies,life,day_fit,calibration,
                    oldpool[offset:offset+4],protocol["calibration_seeds"])
            else:
                chunks=[]
                for s in oldpool[offset:offset+4]:
                    previous=prior[s["pair_index"]]
                    if previous["grid"] is not None:
                        chunks.append({"selections":[previous],"retained_without_refit":True})
                    else:
                        chunks.append(calibration_batch(rt,engines,bodies,profiles,policies,life,day_fit,
                            calibration,[s],protocol["calibration_seeds"],(.4,.6,1.)))
                batch={"selections":[s for c in chunks for s in c["selections"]],"chunks":chunks}
            save(path,batch)
        selections.extend(batch["selections"])
        print(f"V4 fit {offset+4}/96; feasible {sum(s['grid'] is not None for s in selections)}",flush=True)
    selected,balance=balanced_selection(selections,16)
    save(args.output/"pool_selection.json",{"selections":selections,"balance":balance})
    if not selected:
        save(args.output/"result.json",{"protocol":protocol,"balance":balance,"decision":"No balanced cohort"});return
    patients,pp,tt=build_selected(rt,bodies,profiles,policies,life,selected)
    manifest={"protocol":protocol,"selected":selected,"balance":balance,"life_fit":life,
        "clinical_profiles":[asdict(p) for p in profiles],"treatment_profiles":[asdict(p) for p in policies],
        "day_fit":day_fit,"policy_fit":policy_fit}
    save(args.output/"manifest.json",manifest)
    audit=[lookup[i].head(60*STEPS) for i in ids[16:]]
    real=pl.concat(audit);real.write_parquet(args.output/"real_audit.parquet")
    reference=[summaries(f) for f in audit];real_var=variability(real)
    records=[];first=None;accepted=[]
    for c,calendar_seed in enumerate((seed+4019,seed+8011)):
        bank=bank_life(pp,tt,[life["patterns"][s["profile_index"]] for s in selected],
            [(s["profile_index"],s["body_index"]) for s in selected],67,calendar_seed,day_fit,
            [s["hypothesis"]["record_unit_scale"] for s in selected])
        out,challenge=execute_life(rt,engines,patients,pp,tt,[s["mix"] for s in selected],
            [s["hypothesis"]["record_unit_scale"] for s in selected],bank)
        frame,numerical=frame_from_result(patients,out,7,calendar_seed)
        frame=frame.with_columns(pl.lit("SIM-Hovorka-Hybrid-v4").alias("source_file"))
        frame.write_parquet(args.output/f"joint_calendar_{c+1}.parquet")
        record=audit_record(real,frame,numerical,reference,real_var,seed)
        record["insulin_challenge"]=challenge
        accepted.append(numerical_mask(out[5],out[6],out[7]))
        if first is None:first=frame
        else:record["calendar_separation"]=calendar_separation(day_frame(first),day_frame(frame),seed)
        records.append(record);save(args.output/f"calendar_{c+1}.json",record)
        print(json.dumps({"calendar":c+1,"records":len(patients),"gate":record["realism_gate"]["metrics_passed"],
            "accepted":numerical["accepted_people"],"within_sd":record["variability"]["within_sd"],
            "between_sd":record["variability"]["between_sd"],"auc":record["c2st"]["mean_auc"]}),flush=True)
    result={"manifest":manifest,"calendars":records,"real_variability":real_var,
        "both_calendars_accepted":int(np.logical_and.reduce(accepted).sum()),
        "attempted_rows":sum(r["rows"] for r in records),"elapsed_seconds":time.perf_counter()-started,
        "decision":"Research screen; no validated useful-row capacity", "audit_status":"Same reused 64-person T1 development reference"}
    save(args.output/"result.json",result)


if __name__=="__main__":main()
