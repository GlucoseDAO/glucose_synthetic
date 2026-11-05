"""Import immutable experiment records; never modify the forecasting checkout.

Run with the project Python. This deliberately imports measurements and metadata,
not checkpoints, private data, submission code, training orchestration or inpainters.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    root = Path(__file__).resolve().parents[1]
    dest = root / "docs/evidence/forecasting_experiments"
    choices: list[Path] = []
    for arm in ("R.80", "R.81", "R.119", "R.120", "R.122", "R.124", "R.125"):
        choices.extend((source / f"docs/metabonet/results/checks/{arm}").rglob("*"))
    for arm in ("R.80f", "R.81f", "R.121", "R.122", "R.123", "R.124", "R.125"):
        choices.extend((source / f"docs/metabonet/results/checks/physio_battery/{arm}").rglob("*"))
    choices.extend((source / "docs/metabonet/results/synthetic").rglob("*"))
    for name in ("PHYSIOLOGICAL_RESPONSE.md", "SYNTHETIC_PHYSIOLOGICAL_PRETRAIN.md"):
        choices.append(source / "docs/metabonet/models" / name)
    choices.append(source / "docs/metabonet/data/MASKED_SIMULATION.md")
    records = []
    for path in sorted(set(choices)):
        if not path.is_file() or path.suffix not in {".md", ".json", ".csv", ".txt", ".png"}:
            continue
        relative = path.relative_to(source)
        target = dest / "source" / relative
        if target.exists() and sha256(target) != sha256(path):
            raise SystemExit(f"Refusing to replace an existing evidence snapshot: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
        records.append({"source": relative.as_posix(), "file": target.relative_to(root).as_posix(),
                        "sha256": sha256(target), "bytes": target.stat().st_size})
    # Reference the original recipes without importing server orchestration or
    # future-input implementations into this past-only project.
    recipe_names = ["synthetic_smoke.py", "kronlstm_oneday_pretrain.sh",
                    "kronlstm_metabonet_val_pretrain.sh", "kronlstm_masked_sim_pretrain.sh",
                    "kronlstm_physio_sim_pretrain.sh", "physio_synthetic_kronlstm.sh",
                    "physio_oneday_scratch.sh", "physio_battery.sh", "intervention_probe.py",
                    "physio_verdict.py", "mask_synthetic_like_real.py"]
    references = []
    for name in recipe_names:
        path = source / "scripts" / name
        if path.is_file():
            references.append({"source": path.relative_to(source).as_posix(), "sha256": sha256(path),
                               "reason": "reference only; run metadata and results imported"})
    for name in ("src/kronlstm/model.py", "src/kronlstm/spec.py", "src/kronlstm/stream_train.py",
                 "src/metabonet/physio_consistency.py", "src/metabonet/physio_teacher.py",
                 "src/metabonet/synthetic_missingness.py", "tests/test_physio_consistency.py"):
        path = source / name
        if path.is_file():
            references.append({"source": name, "sha256": sha256(path),
                               "reason": "original model/loss implementation reference; no future-input or gap-filling code imported"})
    dirty = subprocess.check_output(["git", "-C", str(source), "status", "--porcelain"], text=True)
    manifest = {
        "schema_version": 1, "snapshot_date": "2026-11-05",
        "source_repository": source.name,
        "source_commit": subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip(),
        "source_worktree_status": dirty.splitlines(),
        "provenance_note": "A worktree snapshot; dirty/untracked source documents are not claimed to exist in the commit.",
        "records": records, "recipe_references": references,
    }
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "IMPORT_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Imported {len(records)} records, {sum(r['bytes'] for r in records):,} bytes to {dest}")


if __name__ == "__main__":
    main()
