#!/usr/bin/env python3
"""Daily statistics of simulated people against real type 1 records, for the realism review Anton Kulaga asked for
(2026-12-02: "numbers of meals and injections per day, drifting of physiological parameters ... everything does
not go out of the realistic boundary").

For every person, over whole days with glucose readings for at least 80 per cent of the day:

- glucose: mean, SD, coefficient of variation, time below 54 and 70, in 70 to 180, above 180 and 250 mg/dL, and
  the day-to-day coefficient of variation of the daily mean;
- hypoglycaemia: episodes a week (15 minutes or more below 70, separated by 30 minutes above);
- meals a day (carb events at least 30 minutes apart) and carbohydrate grams a day;
- boluses a day (0.5 U or more, at least 15 minutes apart), total daily insulin per kilogram, basal share.

The simulated people are read from a counterfactual population folder (``person_*.npz``: 5-minute glucose,
insulin in U per step, carbs in g per step). The real people are read from a MetaboNet-format parquet
(``CGM`` with negative values as masks, ``basal`` in U per 5 minutes, ``bolus`` in U, ``carbs`` or, where carbs
are empty, ``meal_label`` for meal counts only). Both are summarised as the median and the 10th and 90th
percentiles over people. Nothing here judges realism; the numbers go to the review.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

DAY = 288


def events(x, threshold, gap):
    """Start indices of events: runs of steps with x >= threshold, a new event only after ``gap`` quiet steps.

    A long delivery or a meal eaten over several steps is one event (a review, 2026-12-02: the first
    version split such runs and could merge separate events)."""
    on = np.where(x >= threshold)[0]
    out, last = [], -10**9
    for i in on:
        if i - last > gap:
            out.append(i)
        last = i
    return out


def hypo_episodes(g):
    """Runs of 15 minutes or more below 70 mg/dL, counted on the real time axis: a missing reading ends a run,
    and runs closer than 30 minutes apart are one episode."""
    below = np.where(np.isfinite(g), (g < 70).astype(int), 0)
    edges = np.diff(np.concatenate([[0], below, [0]]))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    n, last_end = 0, -10**9
    for s0, e0 in zip(starts, ends):
        if e0 - s0 >= 3:
            if s0 - last_end >= 6:
                n += 1
            last_end = e0
    return n


def person_stats(g, bolus, basal, carbs, meal_flag, bw):
    """g: glucose per 5 min (nan where missing); bolus, basal: U per 5 min; carbs g per 5 min; meal_flag bool."""
    days = len(g) // DAY
    rows = []
    for d in range(days):
        s = slice(d * DAY, (d + 1) * DAY)
        gd = g[s]
        if np.isfinite(gd).mean() < 0.8:
            continue
        v = gd[np.isfinite(gd)]
        r = dict(mean=v.mean(), sd=v.std(), cv=v.std() / v.mean(),
                 tbr54=(v < 54).mean(), tbr70=(v < 70).mean(), tir=((v >= 70) & (v <= 180)).mean(),
                 tar180=(v > 180).mean(), tar250=(v > 250).mean())
        if bolus is not None:
            b, ba = bolus[s], basal[s]
            r["boluses"] = len(events(b, 0.5, 3))
            tdd = float(np.nansum(b) + np.nansum(ba))
            r["tdd_per_kg"] = tdd / bw if bw else np.nan
            r["basal_share"] = float(np.nansum(ba)) / tdd if tdd > 0 else np.nan
        if carbs is not None:
            ev = events(carbs[s], 1.0, 6)
            rescue = [i for i in ev if np.isfinite(gd[i]) and gd[i] < 70]
            r["meals"] = len(ev) - len(rescue)
            r["rescues"] = len(rescue)
            r["carbs"] = float(np.nansum(carbs[s]))
        elif meal_flag is not None:
            r["meals"] = len(events(meal_flag[s].astype(float), 1.0, 6))
        rows.append(r)
    if not rows:
        return None
    out = {k: float(np.nanmean([r[k] for r in rows if k in r])) for k in rows[0]}
    means = np.array([r["mean"] for r in rows])
    out["day_to_day_cv"] = float(means.std() / means.mean()) if len(means) > 2 else np.nan
    out["hypo_per_week"] = hypo_episodes(g) / (np.isfinite(g).sum() / DAY / 7)
    gg = g[np.isfinite(g)]
    out["cv_whole"] = float(gg.std() / gg.mean())             # the consensus CV, over the whole record
    out["days"] = len(rows)
    return out


def eating_pattern(carbs):
    """Per person: eating events a day and their day-to-day SD, snacks (under 20 g) a day, the clock time of the
    first and last eating event, and how regular eating times are (the SD of the first-meal time across days)."""
    days = len(carbs) // DAY
    n, snacks, first, last = [], [], [], []
    for d in range(days):
        c = carbs[d * DAY:(d + 1) * DAY]
        ev = events(c, 1.0, 6)
        sizes = [float(c[i:i + 6].sum()) for i in ev]
        n.append(len(ev)); snacks.append(sum(x < 20 for x in sizes))
        if ev:
            first.append(ev[0] * 5 / 60); last.append(ev[-1] * 5 / 60)
    if not n:
        return {}
    return {"eat_events": float(np.mean(n)), "eat_events_day_sd": float(np.std(n)), "snacks": float(np.mean(snacks)),
            "first_meal_h": float(np.mean(first)) if first else np.nan, "last_meal_h": float(np.mean(last)) if last else np.nan,
            "first_meal_sd_h": float(np.std(first)) if len(first) > 2 else np.nan}


def who_goes_low(per):
    """Time below 70 and above 250 by age group and loop, and the rank correlation of each body parameter's
    deviation from its age group's median with the time below 70 (a review: find who goes low first)."""
    from scipy.stats import spearmanr
    out = {}
    for key in ("_group", "_loop"):
        for v in sorted({p[key] for p in per}, key=str):
            sel = [p for p in per if p[key] == v]
            out[f"{key[1:]}={v}"] = {"people": len(sel),
                                    "tbr70_p50_p90": [round(float(np.percentile([p["tbr70"] for p in sel], q)), 3) for q in (50, 90)],
                                    "tar250_p50_p90": [round(float(np.percentile([p["tar250"] for p in sel], q)), 3) for q in (50, 90)]}
    names = ("kabs", "kmax", "kmin", "Vmx", "p2u", "ki", "ksc")
    have = [p for p in per if p["_dyn"] is not None]
    if have:
        tbr = np.array([p["tbr70"] for p in have])
        for i, n in enumerate(names):
            dev = np.empty(len(have))
            for g in {p["_group"] for p in have}:
                idx = [j for j, p in enumerate(have) if p["_group"] == g]
                vals = np.array([have[j]["_dyn"][i] for j in idx])
                dev[idx] = np.log(vals / np.median(vals))
            out[f"rho(tbr70, log {n} / group median)"] = round(float(spearmanr(dev, tbr).statistic), 3)
        for k in ("_cr", "_cf"):
            out[f"rho(tbr70, {k[1:]})"] = round(float(spearmanr([p[k] for p in have], tbr).statistic), 3)
    return out


def summary(per):
    keys = sorted({k for p in per for k in p if not k.startswith("_")})
    res = {"people": len(per)}
    for k in keys:
        v = np.array([p[k] for p in per if k in p and np.isfinite(p[k])])
        if len(v):
            res[k] = [round(float(np.percentile(v, q)), 3) for q in (5, 10, 25, 50, 75, 90, 95)]
    return res


def simulated(folder, limit):
    per = []
    for f in sorted(glob.glob(str(Path(folder) / "person_*.npz")))[:limit or None]:
        z = np.load(f)
        g = z["cgm"].astype(float)
        ins = z["ins"].astype(float)
        # the series stores total insulin; the basal under it is the 5-minute median outside boluses
        base = np.median(ins)
        bolus = np.clip(ins - base, 0, None)
        basal = ins - bolus
        st = person_stats(g, bolus, basal, z["carb"].astype(float), None, float(z["bw"]) if "bw" in z.files else 0.0)
        if st:
            st.update(eating_pattern(z["carb"].astype(float)))
            st["_group"] = str(z["base_name"]).split("#")[0]
            st["_loop"] = bool(z["loop"])
            st["_dyn"] = z["dynamics"].astype(float) if "dynamics" in z.files else None
            st["_cr"], st["_cf"] = float(z["cr"]), float(z["cf"])
            per.append(st)
    return per


def real(path, column_filter):
    import polars as pl
    d = pl.read_parquet(path)
    if column_filter:
        d = d.filter(pl.col(column_filter))
    per = []
    for (pid,), grp in d.sort("date").group_by(["id"], maintain_order=True):
        g = grp["CGM"].to_numpy().astype(float)
        g[g < 0] = np.nan                                   # masks, never readings
        bolus = np.nan_to_num(grp["bolus"].to_numpy().astype(float))
        basal = np.nan_to_num(grp["basal"].to_numpy().astype(float))
        carbs = grp["carbs"].to_numpy().astype(float) if grp["carbs"].null_count() < len(grp) else None
        meal = (grp["meal_label"].is_not_null()).to_numpy() if carbs is None else None
        w = grp["weight"].drop_nulls()
        st = person_stats(g, bolus, basal, None if carbs is None else np.nan_to_num(carbs), meal,
                          float(w[0]) if len(w) else 0.0)
        if st:
            sex = grp["gender"].drop_nulls()
            st["female"] = float(sex[0] == "Female") if len(sex) else np.nan
            per.append(st)
    return per


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sim", type=Path, required=True)
    ap.add_argument("--sim-limit", type=int, default=600)
    ap.add_argument("--real", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    sim = simulated(args.sim, args.sim_limit)
    res = {"simulated": summary(sim), "real": summary(real(args.real, None)), "who_goes_low": who_goes_low(sim)}
    args.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
