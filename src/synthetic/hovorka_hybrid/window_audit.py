"""Balanced complete-window inputs and two-sided JEPA shape diagnostics.

The encoder is an evaluator, never a glucose generator. Its training includes
Loop/AI-ready data, so this is exploratory and cannot certify an untouched test.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from synthetic.hovorka_hybrid.screen_v2 import save


def complete_day_blocks(frame):
    blocks = []
    f = frame.sort("date")
    for start in range(0, f.height-287, 288):
        block = f.slice(start, 288)
        values = block["CGM"].to_numpy()
        delta = np.diff(block["date"].to_numpy()).astype("timedelta64[s]").astype(int)
        if np.all(np.isfinite(values)) and np.min(values)>0 and np.all(delta==300):
            blocks.append(block)
    return blocks


def prepare(real, synthetic, output, seed=42, windows_each=4):
    rng = np.random.default_rng(seed)
    banks = []
    for path in (real, synthetic):
        bank = {}
        for f in pl.read_parquet(path).select("id", "date", "CGM").partition_by("id", maintain_order=True):
            blocks = complete_day_blocks(f)
            if len(blocks)>=windows_each:
                bank[f["id"][0]] = blocks
        banks.append(bank)
    count = min(32, len(banks[0]), len(banks[1]))
    if count<4:
        raise ValueError("Too few people with four fully observed contiguous days for a shape comparison")
    output.mkdir(parents=True, exist_ok=True)
    metadata = {"sources": [str(real), str(synthetic)], "people_each": count, "windows_per_person": windows_each,
        "windows_each_source": count*windows_each, "eligible_people": [len(b) for b in banks],
        "seed": seed, "scope": "Complete CGM days only, no filling; clean-window selection bias; encoder removes absolute glucose level",
        "encoder_provenance": "Existing JEPA encoder trained on Loop/AI-ready; exploratory, not an independent final realism certificate"}
    for label, bank in zip(("real", "synthetic"), banks, strict=True):
        chosen = rng.choice(sorted(bank), count, replace=False).tolist()
        frames = []
        for uid in chosen:
            indices = rng.choice(len(bank[uid]), windows_each, replace=False)
            frames.extend(bank[uid][i] for i in sorted(indices))
        pl.concat(frames).sort("id", "date").write_parquet(output/f"{label}_balanced.parquet")
        metadata[f"{label}_ids"] = chosen
    save(output/"sampling.json", metadata)
    return metadata


def compare(prepared, checkpoint):
    from jepa_embed.encoder import load_encoder
    from jepa_embed.compare import embed_windows, nearest_real
    encoder = load_encoder(checkpoint)
    embeddings = []
    groups = []
    for label in ("real", "synthetic"):
        rows = []
        owners = []
        for f in pl.read_parquet(prepared/f"{label}_balanced.parquet").partition_by("id", maintain_order=True):
            a = f.sort("date")["CGM"].to_numpy().astype(np.float32).reshape(-1, 288)
            rows.extend(a)
            owners.extend([f["id"][0]]*len(a))
        embeddings.append(embed_windows(encoder, np.stack(rows)))
        groups.append(np.array(owners))
    real, synth = embeddings
    trials = []
    for seed in (41, 42, 43):
        rng = np.random.default_rng(seed)
        people = np.unique(groups[0])
        rng.shuffle(people)
        split = len(people)//2
        a = real[np.isin(groups[0], people[:split])]
        b = real[np.isin(groups[0], people[split:])]
        n = min(len(a), len(b), len(synth))
        a, b, s = [x[rng.choice(len(x), n, replace=False)] for x in (a, b, synth)]
        floor = np.maximum(nearest_real(a, b)[1], 0)
        precision = np.maximum(nearest_real(a, s)[1], 0)
        coverage = np.maximum(nearest_real(s, b)[1], 0)
        radius = float(np.percentile(floor, 90))
        trials.append({"seed": seed, "windows_each": n, "real_groups_disjoint": True,
            "real_real_median_distance": float(np.median(floor)),
            "synthetic_to_real_median_distance": float(np.median(precision)),
            "real_to_synthetic_median_distance": float(np.median(coverage)),
            "synthetic_to_real_ratio": float(np.median(precision)/max(np.median(floor), 1e-8)),
            "real_to_synthetic_ratio": float(np.median(coverage)/max(np.median(floor), 1e-8)),
            "precision_proxy_at_real_p90_radius": float(np.mean(precision<=radius)),
            "coverage_proxy_at_real_p90_radius": float(np.mean(coverage<=radius))})
    result = {"checkpoint": str(checkpoint), "trials": trials,
        "median_precision_proxy": float(np.median([t["precision_proxy_at_real_p90_radius"] for t in trials])),
        "median_coverage_proxy": float(np.median([t["coverage_proxy_at_real_p90_radius"] for t in trials])),
        "warning": "Global-radius exploratory shape proxies, not formal generative precision/recall, body counts or forecast utility; encoder saw overlapping source families"}
    save(prepared/"bidirectional.json", result)
    return result


def family_classifier(run, seed=20261028):
    """Keep all configurations derived from one clinical source in one fold."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold
    from synthetic.uva_padova.long_stay_probe import day_frame
    manifest = json.loads((run/"manifest.json").read_text(encoding="utf-8"))
    parent = {f"joint_{s['pair_index']:03}": s["clinical_profile"] for s in manifest["selected"]}
    r = day_frame(pl.read_parquet(run/"real_audit.parquet"))
    s = day_frame(pl.read_parquet(run/"joint_calendar_1.parquet"))
    n = min(r.height, s.height)
    r, s = r.sample(n, seed=seed), s.sample(n, seed=seed)
    columns = ["mean_g", "tbr70", "tar250"]
    x = np.vstack([r.select(columns).to_numpy(), s.select(columns).to_numpy()])
    y = np.r_[np.zeros(n), np.ones(n)]
    groups = np.array(["real:"+uid for uid in r["id"]] + ["synthetic:"+parent[uid] for uid in s["id"]])
    auc = []
    for train, test in StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(x, y, groups):
        assert set(groups[train]).isdisjoint(groups[test])
        model = RandomForestClassifier(n_estimators=100, min_samples_leaf=10, max_depth=6,
                                       n_jobs=1, random_state=seed)
        model.fit(x[train], y[train])
        auc.append(float(roc_auc_score(y[test], model.predict_proba(x[test])[:, 1])))
    result = {"representation": columns, "fold_auc": auc, "mean_auc": float(np.mean(auc)),
        "real_parent_groups": r["id"].n_unique(), "synthetic_parent_groups": len(set(parent.values())),
        "grouping": "Real person and synthetic originating clinical profile; all derived template variants stay together",
        "warning": "Daily-summary classifier only; not full-window realism or forecasting utility"}
    save(run/"window_audit/family_classifier.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "compare", "family"))
    parser.add_argument("--run", type=Path, default=Path("data/output/hovorka_hybrid_v3"))
    parser.add_argument("--checkpoint", type=Path, default=Path("fixtures/jepa_zoo/encoders/jepa-288/encoder_best.pt"))
    args = parser.parse_args()
    folder = args.run/"window_audit"
    if args.mode=="prepare":
        result = prepare(args.run/"real_audit.parquet", args.run/"joint_calendar_1.parquet", folder)
    elif args.mode=="compare":
        result = compare(folder, args.checkpoint)
    else:
        result = family_classifier(args.run)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
