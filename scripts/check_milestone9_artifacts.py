"""Inventory retrieved selected checkpoint bundles without loading model code."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ("best_model.pt", "scalers.json", "tuning_meta.json", "best_info.json")


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    if not args.root.is_dir():
        raise SystemExit(f"No transferred run root: {args.root}")
    known = {}
    for path in (ROOT / "docs/evidence/forecasting_experiments/source").rglob("full_ilet_best_metrics.csv"):
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("weights_sha256"):
                    known.setdefault(row["weights_sha256"], []).append(path.relative_to(ROOT).as_posix())
    reports = []
    for path in sorted(args.root.rglob("tuning_meta.json")):
        folder = path.parent
        missing = [name for name in REQUIRED if not (folder / name).is_file()]
        meta = json.loads(path.read_text(encoding="utf-8"))
        digest = file_hash(folder / "best_model.pt") if (folder / "best_model.pt").is_file() else None
        reports.append({"run": str(folder), "missing": missing, "sha256": digest,
                        "matches_archived_accuracy_records": known.get(digest, []),
                        "selected_weights_verified": digest in known,
                        "input_steps": meta.get("input_steps"), "horizon": meta.get("horizon"),
                        "streaming": bool(meta.get("kronlstm_stream")),
                        "physio_weight": meta.get("kronlstm_physio_weight", 0),
                        "eligible_for_original_one_day_comparison": meta.get("input_steps") == 288
                            and not meta.get("kronlstm_stream") and not missing and digest in known})
    print(json.dumps({"bundles": reports}, indent=2))
    if not reports or any(r["missing"] or not r["selected_weights_verified"] for r in reports):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
