"""Publish aggregate-only tables/curves from a completed strict checkpoint run.

Private participant keys and per-origin predictions remain in data/output/.
Every model must have exactly the same origin order, targets and window hash.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from synthetic.past_only_probe import ROUTES, bootstrap_difference


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("data/output/physiology_review/training_comparison"))
    parser.add_argument("--out", type=Path, default=Path("docs/results/training_comparison"))
    args = parser.parse_args()
    records = json.loads((args.run / "comparison.json").read_text())
    if not records:
        raise ValueError("No completed models")
    baseline = None
    published = []
    for record in records:
        label = record["label"]
        if not label or not all(c.isalnum() or c in "_.-" for c in label):
            raise ValueError("Invalid model label")
        with np.load(args.run / f"{label}.npz", allow_pickle=False) as loaded:
            data = {k: loaded[k].copy() for k in loaded.files}
        if record['origins'] != len(data['base']) or record['people'] != len(np.unique(data['subjects'])):
            raise ValueError(f"Cohort size disagrees with predictions: {label}")
        if abs(float(data['per_origin_mard'].mean()) - record['mard']) > 1e-6:
            raise ValueError(f"MARD disagrees with saved measurements: {label}")
        for name in ROUTES:
            measured = float(data[f'delta__{name}__60'][:, 23].astype(np.float64).mean())
            if abs(measured - record['routes'][name]['mean_change_120min_mgdl']) > 1e-4:
                raise ValueError(f"Response disagrees with saved measurements: {label}/{name}")
        if baseline is None:
            baseline = data
        for name in ("keys", "subjects", "truth"):
            equal = (np.array_equal(data[name], baseline[name], equal_nan=True)
                     if name == "truth" else np.array_equal(data[name], baseline[name]))
            if not equal:
                raise ValueError(f"Unpaired origins or targets: {label}/{name}")
        if record["windows_sha256"] != records[0]["windows_sha256"]:
            raise ValueError("Different frozen input windows")
        if not np.isfinite(data["base"]).all():
            raise ValueError(f"Nonfinite forecasts: {label}")
        item = {k: record[k] for k in ("label", "protocol", "origins", "people", "mard", "mae_mgdl",
                                       "mard_by_horizon", "weights_sha256", "windows_sha256",
                                       "checkpoint_bundle_sha256", "architecture_source_sha256",
                                       "forecasting_commit", "device", "batch_size", "torch_version", "inference_dtype")}
        item["paired_mard_vs_baseline"] = bootstrap_difference(
            baseline["per_origin_mard"], data["per_origin_mard"], data["subjects"])
        item["routes"] = record["routes"]
        for name in ROUTES:
            d = data[f"delta__{name}__60"][:, 23]
            reference = baseline[f"delta__{name}__60"][:, 23]
            item["routes"][name]["mean_response_ci"] = bootstrap_difference(
                np.zeros_like(d), d, data["subjects"])
            item["routes"][name]["paired_response_vs_baseline"] = bootstrap_difference(
                reference, d, data["subjects"])
            sign = ROUTES[name][2]
            item["routes"][name]["paired_right_sign_share_vs_baseline"] = bootstrap_difference(
                (sign * reference > 0).astype(float), (sign * d > 0).astype(float), data["subjects"])
        item["meal_bolus_offset"] = record["meal_bolus_offset"]
        item["origin_order_sha256"] = hashlib.sha256(
            json.dumps(data["keys"].tolist(), separators=(",", ":")).encode()).hexdigest()
        item['source_predictions_sha256'] = hashlib.sha256((args.run / f'{label}.npz').read_bytes()).hexdigest()
        published.append(item)
    result = {"evaluation_kind": "fresh strict past-only checkpoint inference",
              "date": "2026-11-05", "models": published,
              "interval_method": "paired origin-weighted person-cluster percentile bootstrap; 2000 draws; seed 42",
              "limitations": ["Known-person monitoring benchmark; not an untouched final test",
                              "Conditional-trained checkpoints evaluated with all future inputs withheld",
                              "Only origins already logging both event channels; different from historical full cohort",
                              "Confidence intervals conditional on these checkpoints; no training-seed uncertainty",
                              "Four response routes are descriptive, not a new preregistered success criterion",
                              "No multiplicity adjustment; response intervals are descriptive",
                              "Response plausibility is not a calibrated causal treatment effect"]}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "comparison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    lines = ["# Fresh strict past-only comparison", "",
             f"Completed checkpoint inference on the same frozen {published[0]['origins']:,} origins from {published[0]['people']} people. "
             "Every call reads 288 past/current steps; all future values are withheld and memory resets at every origin.", "",
             "The checkpoints were originally trained with carbohydrate announcements; this run withholds them. "
             "It includes only origins already logging both event channels. Historical conditional-probe "
             "tables use a different protocol and must not be pooled with this run.", "",
             "| Model | MARD (%) | MAE (mg/dL) | MARD difference vs real [95% CI] | Sign / 4 | Dose / 4 |",
             "|---|---:|---:|---|---:|---:|"]
    for row in published:
        paired = row["paired_mard_vs_baseline"]
        lo, hi = paired["ci95"]
        signs = sum(r["sign"] for r in row["routes"].values())
        doses = sum(r["dose"] for r in row["routes"].values())
        lines.append(f"| {row['label']} | {row['mard']:.3f} | {row['mae_mgdl']:.2f} | "
                     f"{paired['right_minus_left']:+.3f} [{lo:+.3f}, {hi:+.3f}] | {signs} | {doses} |")
    lines += ["", "MARD/MAE equally average endpoints at 30, 60, 90 and 120 minutes. "
              "Intervals resample whole people, preserving paired windows (2,000 draws, seed 42). "
              "They do not include training-seed uncertainty.", "",
              "| Model | 60 g carbs at origin | 60 g carbs -30 min | 6 U insulin at origin | 6 U insulin -30 min |",
              "|---|---:|---:|---:|---:|"]
    for row in published:
        cells = []
        for name in ROUTES:
            route = row["routes"][name]
            cells.append(f"{route['mean_change_120min_mgdl']:+.1f} ({'pass' if route['sign'] else 'fail'})")
        lines.append(f"| {row['label']} | " + " | ".join(cells) + " |")
    lines += ["", "Responses are mean forecast changes in mg/dL at 120 minutes, followed by the "
              "sign verdict. Passing requires the correct mean direction and >=80% correct-sign origins; "
              "meal responses also need a positive mean at 60 minutes. Dose growth is checked separately.", "",
              "Model labels: `real` = R.119 scratch; `synthetic_realval` = R.120 pretrain; "
              "`synthetic_tail` = R.119 pretrain; `finetune_tail` = R.119 fine-tune; "
              "`finetune_realval` = R.120 fine-tune.", "",
              "![Strict response curves](responses.png)", "",
              "Full response confidence intervals, checkpoint/input hashes and runtime provenance "
              "are in comparison.json. Participant keys and raw arrays remain outside Git.", ""]
    (args.out / "COMPARISON.md").write_text("\n".join(lines), encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    titles = ("60 g carbs at origin", "60 g carbs 30 min earlier", "6 U insulin at origin", "6 U insulin 30 min earlier")
    for axis, name, title in zip(axes.flat, ROUTES, titles):
        for row in published:
            axis.plot(np.arange(1, 25) * 5, row["routes"][name]["mean_curve_mgdl"], label=row["label"])
        axis.axhline(0, color="#777777", linewidth=0.7)
        axis.set_title(title)
        axis.set_xlabel("Minutes after forecast origin")
        axis.set_ylabel("Mean forecast change (mg/dL)")
        axis.grid(alpha=0.18)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9)
    fig.suptitle("Fresh one-day KronLSTM probes: every future input withheld", fontsize=14)
    fig.text(0.5, 0.93, f"{published[0]['origins']:,} matched origins / {published[0]['people']} people; mean curves; endpoint intervals in comparison.json", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.11, 1, 0.91))
    fig.savefig(args.out / "responses.png", dpi=170, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    print(f"Published aggregate evidence for {len(published)} aligned models to {args.out}")


if __name__ == "__main__":
    main()
