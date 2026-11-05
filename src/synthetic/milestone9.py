"""Reproduce Milestone 9 comparisons from hashed, aggregate experiment records.

This is an evidence replay, not fresh checkpoint inference. Historical response
probes retained announced carbs; selecting history routes does not change that.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EVIDENCE = ROOT / "docs/evidence/forecasting_experiments"
DEFAULT_OUTPUT = ROOT / "docs/results/historical_response_tests"
ROUTES = {
    "carbs_logged_at_origin": (1, "60 g carbs at origin"),
    "carbs_logged_30min_before": (1, "60 g carbs 30 min earlier"),
    "bolus_at_origin": (-1, "6 U insulin at origin"),
    "bolus_30min_before": (-1, "6 U insulin 30 min earlier"),
}
ARMS = {
    "R119_scratch": ("R.123/R119_scratch", "R.119/scratch", "one_day", "Real only"),
    "R119_pretrain": ("R.121/R119_pretrain", "R.119/pretrain", "one_day", "Synthetic pretrain"),
    "R119_finetune": ("R.121/R119_finetune", "R.119/finetune", "one_day", "Synthetic -> real"),
    "R120_pretrain": ("R.121/R120_pretrain", "R.120/pretrain", "one_day", "Synthetic, real-val selection"),
    "R120_finetune": ("R.121/R120_finetune", "R.120/finetune", "one_day", "Real-val pretrain -> real"),
    "R122_pretrain": ("R.122/R122_pretrain", "R.122/pretrain", "one_day", "Masked synthetic pretrain"),
    "R122_finetune": ("R.122/R122_finetune", "R.122/finetune", "one_day", "Masked synthetic -> real"),
    "R80_real_physio": ("R.80f", "R.80", "streaming", "Real + physiological loss"),
    "R124_pretrain": ("R.124/R124_pretrain", "R.124/pretrain", "streaming", "Synthetic, ordinary loss"),
    "R124_finetune": ("R.124/R124_finetune", "R.124/finetune", "streaming", "Ordinary pretrain -> real physio"),
    "R125_pretrain": ("R.125/R125_pretrain", "R.125/pretrain", "streaming", "Synthetic + physiological loss"),
    "R125_finetune": ("R.125/R125_finetune", "R.125/finetune", "streaming", "Physio pretrain -> real physio"),
}


def evidence_record_path(record_file: str) -> Path:
    """Resolve both original and relocated manifest locators without changing frozen metadata."""
    original = Path(record_file)
    for prefix in (Path("evidence/milestone9"), Path("docs/evidence/milestone9"), Path("docs/evidence/forecasting_experiments")):
        if original.is_relative_to(prefix):
            return original.relative_to(prefix)
    raise ValueError(f"Unrecognized evidence record location: {record_file}")


def verify_evidence(evidence: Path) -> dict[str, Any]:
    manifest = json.loads((evidence / "IMPORT_MANIFEST.json").read_text(encoding="utf-8"))
    for record in manifest["records"]:
        # The manifest uses repository-relative paths; constrain reads to this bundle.
        rel = evidence_record_path(record["file"])
        path = (evidence / rel).resolve()
        if not path.is_relative_to(evidence.resolve()):
            raise ValueError(f"Evidence path escapes the bundle: {rel}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"Evidence hash mismatch: {rel}")
    return manifest


def at(route: dict[str, Any], size: int, minute: int) -> float:
    value = float(route[f"{size}g"]["all"][f"{minute}min"])
    if not math.isfinite(value):
        raise ValueError("Nonfinite response measurement")
    return value


def route_verdict(probes: dict[str, Any], route: str) -> dict[str, Any]:
    sign, _ = ROUTES[route]
    values = probes[route]
    share = float(values["60g"]["share_right_sign_120min"])
    if not math.isfinite(share) or not 0 <= share <= 1:
        raise ValueError("Invalid right-sign share")
    d60, d120 = at(values, 60, 60), at(values, 60, 120)
    return {
        "sign": sign * d120 > 0 and share >= 0.8 and (sign < 0 or d60 > 0),
        "dose": all(sign * at(values, a, 120) < sign * at(values, b, 120)
                    for a, b in ((30, 60), (60, 90))),
        "share_right_sign_120min": share,
        "change_120min_mgdl": d120,
        "curve_minutes": [30, 60, 90, 120],
        "curve_mgdl": [at(values, 60, m) for m in (30, 60, 90, 120)],
    }


def replay(evidence: Path) -> dict[str, Any]:
    manifest = verify_evidence(evidence)
    source = evidence / "source/docs/metabonet/results/checks"
    results = []
    for label, (battery, training, group, description) in ARMS.items():
        folder = source / "physio_battery" / battery
        meta_path = source / training / "tuning_meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        if group == "one_day" and (meta.get("input_steps") != 288 or meta.get("kronlstm_stream")):
            raise ValueError(f"{label} is not a verified one-day window model")
        saved = json.loads((folder / "VERDICT.json").read_text())
        for pair in ("ilet", "livia"):
            files = list(folder.glob(f"*_{pair}.json"))
            if len(files) != 1:
                raise ValueError(f"Expected one {pair} probe in {folder}")
            raw = json.loads(files[0].read_text())
            old = next(v for v in saved if v["pair"] == raw["pair"])
            routes = {route: route_verdict(raw["probes"], route) for route in ROUTES}
            for route, reading in routes.items():
                for criterion in ("sign", "dose"):
                    if reading[criterion] != old["routes"][route][criterion]:
                        raise ValueError(f"Archived verdict disagreement: {label}/{pair}/{route}/{criterion}")
            offset = abs(at(raw["probes"]["meal_and_bolus_at_origin"], 60, 120)) < abs(
                at(raw["probes"]["carbs_logged_at_origin"], 60, 120))
            if offset != old["offset"]:
                raise ValueError(f"Archived offset verdict disagreement: {label}/{pair}")
            score = float(raw["mard_withheld"])
            metric_path = source / training / "full_ilet_best_metrics.csv"
            weight_hash = None
            rmse = None
            if pair == "ilet" and metric_path.exists():
                with metric_path.open(newline="") as handle:
                    metrics = list(csv.DictReader(handle))[-1]
                precise = float(metrics["full_ilet_forward_mard"])
                score = precise
                rmse = float(metrics["full_ilet_forward_rmse"])
                weight_hash = metrics.get("weights_sha256") or None
            results.append({
                "label": label, "description": description, "comparison_group": group, "pair": pair,
                "origins": raw["origins"], "horizon_steps": raw["horizon_steps"],
                "input_steps": meta.get("input_steps"), "streaming": meta.get("kronlstm_stream", group == "streaming"),
                "physio_weight": meta.get("kronlstm_physio_weight", None if not meta else 0),
                "strict_mard": score, "strict_rmse_mean_of_four_horizons": rmse,
                "probe_withheld_mard": float(raw["mard_withheld"]),
                "accuracy_source": "full_ilet_best_metrics.csv" if pair == "ilet" and metric_path.exists() else "probe JSON",
                "weights_sha256": weight_hash,
                "response_context": "Historical conditional forecasts with announced carbohydrates retained",
                "routes": routes, "meal_bolus_offset": offset,
                "past_route_sign_passes": sum(r["sign"] for r in routes.values()),
                "past_route_dose_passes": sum(r["dose"] for r in routes.values()),
                "source_probe": files[0].relative_to(evidence).as_posix(),
            })
    return {
        "schema_version": 1, "evaluation_kind": "archived aggregate evidence replay",
        "source_commit": manifest["source_commit"], "verified_source_files": len(manifest["records"]),
        "protocol": {"right_sign_share_min": 0.8, "carbs_g": [30, 60, 90], "insulin_u": [3, 6, 9],
                     "response_horizons_min": [30, 60, 90, 120],
                     "uncertainty": "Not estimable from the available aggregates; no confidence intervals claimed",
                     "fresh_inference": False,
                     "warning": "History-route probes still used announced future carbs. Strict MARD is a separate reading."},
        "results": results,
    }


def render(result: dict[str, Any]) -> str:
    lines = ["# Reproduced Milestone 9 evidence", "",
             f"Verified {result['verified_source_files']} source files against the import manifest. "
             "Recomputed every selected sign/dose/offset verdict and checked it against the archived verdict.", "",
             "**Evidence replay, not fresh inference.** Response measurements below came from conditional "
             "forecasts with announced carbohydrates retained. Strict MARD was evaluated separately with "
             "announcements withheld. Accuracy uses the selected-checkpoint monitoring CSV when available; "
             "the probe's own withheld MARD is also preserved in comparison.json. These readings differ "
             "for some streaming runs and are not silently equated. Aggregate records do not support "
             "paired confidence intervals or MAE.", ""]
    for group, title in (("one_day", "One-day window models"), ("streaming", "Streaming models (separate comparison)")):
        lines += [f"## {title}", "",
                  "iLet: 3,173 origins from 88 people. Monitoring benchmark, not an untouched final test.", "",
                  "| Model | Strict MARD (%) | Sign checks / 4 | Dose checks / 4 | Carbs at origin | Carbs -30 min | Insulin at origin | Insulin -30 min |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for row in result["results"]:
            if row["comparison_group"] != group or row["pair"] != "ilet":
                continue
            values = " | ".join(f"{row['routes'][r]['change_120min_mgdl']:+.1f}" for r in ROUTES)
            lines.append(f"| {row['label']}: {row['description']} | {row['strict_mard']:.3f} | "
                         f"{row['past_route_sign_passes']} | {row['past_route_dose_passes']} | {values} |")
        lines += ["", "Responses are mean forecast changes at 120 minutes in mg/dL for 60 g carbs or 6 U insulin. "
                  "Positive carbs / negative insulin is the expected direction. A correct mean alone does not pass "
                  "the sign rule: at least 80% of origins must have the correct sign.", ""]
    lines += ["## Interpretation", "",
              "The one-day synthetic pretrains improve selected history-event responses over scratch. "
              "Fine-tuning can weaken or erase those responses. The matched R119 fine-tune has worse strict "
              "MARD than scratch (19.300 vs 19.265); synthetic pretraining has not demonstrated an accuracy gain.", "",
              "The streaming physiological pretrain improves selected responses relative to the ordinary "
              "synthetic pretrain. Real-data physiological loss is also effective. Neither synthetic fine-tune "
              "beats the real-data physiological control on strict MARD. These observations do not establish "
              "that synthetic data is necessary, or that a larger response is more clinically accurate.", "",
              "Livia's results are included in comparison.json and comparison.csv as a separate single-person "
              "check. Insulin-speed settings differ across historical recipes; do not pool those bolus results.", "",
              "See [methods](../../physiology_review/METHODS.md) and [artifact verification](../../physiology_review/ARTIFACTS.md) for limitations and fresh-run requirements.", ""]
    return "\n".join(lines)


def plot(result: dict[str, Any], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for group in ("one_day", "streaming"):
        rows = [r for r in result["results"] if r["comparison_group"] == group and r["pair"] == "ilet"]
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
        for axis, route in zip(axes.flat, ROUTES):
            for row in rows:
                values = row["routes"][route]
                axis.plot(values["curve_minutes"], values["curve_mgdl"], marker="o", markersize=3,
                          label=row["label"])
            axis.axhline(0, color="#777777", linewidth=0.7)
            axis.set_title(ROUTES[route][1], fontsize=11)
            axis.set_xlabel("Minutes after forecast origin")
            axis.set_ylabel("Mean forecast change (mg/dL)")
            axis.set_xticks([30, 60, 90, 120])
            axis.grid(alpha=0.18)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9)
        fig.suptitle(f"{'One-day window' if group == 'one_day' else 'Streaming'} KronLSTM: historical iLet response probes", fontsize=14)
        fig.text(0.5, 0.93, "Announced carbs retained; aggregate measurements; uncertainty unavailable", ha="center", fontsize=10)
        fig.tight_layout(rect=(0, 0.09, 1, 0.91))
        fig.savefig(out / f"{group}_responses.png", dpi=170, facecolor="white", bbox_inches="tight", pad_inches=0.2)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    result = replay(args.evidence)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "comparison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (args.out / "COMPARISON.md").write_text(render(result), encoding="utf-8")
    flat = []
    for row in result["results"]:
        for route, values in row["routes"].items():
            flat.append({k: row[k] for k in ("label", "comparison_group", "pair", "origins", "strict_mard")} |
                        {"route": route} | {k: values[k] for k in ("sign", "dose", "share_right_sign_120min", "change_120min_mgdl")})
    with (args.out / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    if not args.no_plots:
        plot(result, args.out)
    print(f"Verified {result['verified_source_files']} files; replayed {len(result['results'])} model/cohort records. Wrote {args.out}")


if __name__ == "__main__":
    main()
