"""One exploratory repair attempt for the Hovorka-Deichmann realism misses."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from synthetic.hovorka_deichmann.capacity_probe import (
    add_upstream_to_path,
    results_to_frame,
    upstream_commit,
)
from synthetic.uva_padova.long_stay_probe import day_frame, gate_against_v4, spread

CARB_SCALE = 0.65
CALIBRATION_TARGET_MMOL = 6.5
SENSOR_AUTOCORRELATION = 0.95
SENSOR_NOISE_STD_MMOL = 0.15


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--patients", type=int, default=6)
    parser.add_argument("--days", type=int, default=14)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    began = time.perf_counter()
    upstream = args.upstream.resolve()
    add_upstream_to_path(upstream)
    try:
        import src.input as input_module
        from src.export import ExportConfig
        from src.simulation import run_simulation
        from src.simulation_config import SimulationConfig
    except ImportError as exc:
        raise RuntimeError(f"Could not import upstream checkout {upstream}") from exc

    original_carbs = input_module._CARBS_BY_COUNT
    input_module._CARBS_BY_COUNT = {
        count: {
            slot: max(1, round(grams * CARB_SCALE))
            for slot, grams in slots.items()
        }
        for count, slots in original_carbs.items()
    }
    try:
        config = SimulationConfig(
            n_patients=args.patients,
            n_days=args.days,
            international_unit=True,
            random_scenarios=True,
            random_seed=args.seed,
            enable_plots=False,
            calibration_target_glycemia_mmol=CALIBRATION_TARGET_MMOL,
            noise_std=SENSOR_NOISE_STD_MMOL,
            noise_autocorr=SENSOR_AUTOCORRELATION,
        )
        payload = run_simulation(
            config,
            ExportConfig(export_to_parquet=False, export_to_csv=False),
            return_results=True,
            return_diagnostics=True,
            show_progress=False,
            show_summary=False,
        )
    finally:
        input_module._CARBS_BY_COUNT = original_carbs

    if not isinstance(payload, tuple):
        raise RuntimeError("Upstream simulation did not return diagnostics")
    results, diagnostics = payload
    frame = results_to_frame(results, args.days, args.seed)
    gate = gate_against_v4(frame)
    variability = spread(day_frame(frame))
    failed = [row["metric"] for row in gate["metrics"] if not row["inside"]]
    report: dict[str, Any] = {
        "model": "experimental Hovorka-Deichmann patient generator",
        "upstream_commit": upstream_commit(upstream),
        "scope": (
            "single post-hoc engineering repair attempt; not an independent validation"
        ),
        "changes": {
            "meal_carbohydrate_scale": CARB_SCALE,
            "calibration_target_glycemia_mmol": CALIBRATION_TARGET_MMOL,
            "sensor_noise_autocorrelation": SENSOR_AUTOCORRELATION,
            "sensor_noise_stationary_sd_mmol": SENSOR_NOISE_STD_MMOL,
        },
        "experiment": {
            "accepted_patients": args.patients,
            "days": args.days,
            "seed": args.seed,
            "five_minute_rows": frame.height,
            "seconds": round(time.perf_counter() - began, 1),
        },
        "acceptance": diagnostics,
        "realism_gate": gate,
        "failed_metrics": failed,
        "variability": variability,
        "interpretation": (
            "A pass would show that some marginal misses are configurable. It would "
            "not validate the independently sampled population, exercise model, "
            "longitudinal capacity, or forecasting utility."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "experiment": report["experiment"],
                "acceptance": diagnostics,
                "realism_passed": gate["passed"],
                "failed_metrics": failed,
                "variability": variability,
            },
            indent=2,
        )
    )
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    sys.exit(main())
