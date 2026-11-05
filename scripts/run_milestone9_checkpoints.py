"""Fresh one-day, past-only KronLSTM probes using the existing forecasting runtime.

No source files in the forecasting checkout are modified. Its existing input
window loader and architecture are optional dependencies for this GPU rerun;
only past histories are passed to the model. Run --export-only to freeze the
local evaluation histories without weights. Outputs contain private origin keys
and must remain under ignored data/ paths.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import subprocess
import time

import numpy as np

from synthetic.past_only_probe import bootstrap_difference, evaluate, validate_windows


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--forecasting-repo", type=Path, required=True)
    p.add_argument("--pair", type=Path)
    p.add_argument("--windows", type=Path, default=Path("data/processed/physiology_review/windows.npz"))
    p.add_argument("--export-only", action="store_true")
    p.add_argument("--run", action="append", default=[], help="LABEL=selected_run_directory; first is baseline")
    p.add_argument("--out", type=Path, default=Path("data/output/physiology_review/training_comparison"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()
    os.environ.setdefault("TRITON_CACHE_DIR", str(Path(__file__).resolve().parents[1] / ".cache/triton"))
    if not (args.forecasting_repo / "src/kronlstm/spec.py").is_file():
        p.error("--forecasting-repo must contain the original KronLSTM implementation")
    if args.batch_size < 1:
        p.error("--batch-size must be positive")
    if not args.export_only and not args.run:
        p.error("supply --run LABEL=directory, or use --export-only")
    runs = []
    for item in args.run:
        label, sep, value = item.partition("=")
        if not sep or not label or not all(c.isalnum() or c in "_.-" for c in label):
            p.error("run labels may contain only letters, digits, '.', '_' and '-'")
        folder = Path(value)
        missing = [n for n in ("best_model.pt", "scalers.json", "tuning_meta.json", "best_info.json")
                   if not (folder / n).is_file()]
        if missing:
            p.error(f"{label}: missing {', '.join(missing)} in {folder}")
        meta = json.loads((folder / "tuning_meta.json").read_text())
        if meta.get("input_steps") != 288 or meta.get("kronlstm_stream") or meta.get("post_gap_steps"):
            p.error(f"{label}: requires an original nonstreaming 288-step forecasting checkpoint")
        if any(meta.get(k) for k in ("kronlstm_static", "kronlstm_clock", "kronlstm_wearables")):
            p.error(f"{label}: this adapter does not implement static/clock/wearable inputs")
        runs.append((label, folder, meta))
    if len({x[0] for x in runs}) != len(runs):
        p.error("run labels must be unique")
    # Reuse the source architecture/input-loader dependencies, never its submit
    # entry point, training loop, or cluster launchers.
    sys.path.insert(0, str(args.forecasting_repo.resolve() / "src"))
    if args.pair:
        from metabonet.ilet_period_monitor import IletPeriodMonitor
        monitor = IletPeriodMonitor(args.pair.resolve(), certificate=None, past=288, post=0,
                                    full=True, carb_grams=True, expected=(3173, 88))
        history = monitor.windows[:, :288, :4].copy()
        truth = monitor.truth[:, :24].copy()
        subjects = monitor.subjects.astype(str)
        # Isolate amount changes from introducing a previously unlogged channel.
        keep = (np.isfinite(history[:, -1, 0]) & (history[:, -1, 0] > 0)
                & (np.nan_to_num(history[:, :, 2]) > 0).any(axis=1)
                & (np.nan_to_num(history[:, :, 3]) > 0).any(axis=1))
        history, truth, subjects = history[keep], truth[keep], subjects[keep]
        keys = np.asarray([[str(v) for v in k] for k in monitor.keys])[keep]
        validate_windows(history, truth, subjects)
        about = {"protocol": "strict 288-step histories; both event channels previously logged",
                 "source_origins": 3173, "retained_origins": len(history),
                 "pair_sha256": monitor.meta["pair_sha256"], "monitor_sha256": monitor.meta["monitor_sha256"]}
        args.windows.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.windows, history=history, truth=truth, subjects=subjects,
                            keys=keys, about=np.array(json.dumps(about)))
        print(f"Exported {len(history)} strict one-day histories to {args.windows}", flush=True)
    if args.export_only:
        return
    with np.load(args.windows, allow_pickle=False) as data:
        history, truth, subjects, keys = (data[n].copy() for n in ("history", "truth", "subjects", "keys"))
        window_provenance = json.loads(str(data["about"]))
    validate_windows(history, truth, subjects)
    from common.data.history_gaps import HistoryRule, mask_history
    from common.scalers import load_scalers
    from kronlstm.spec import KronLSTMFamilySpec
    import torch
    args.out.mkdir(parents=True, exist_ok=True)
    summaries = []
    errors = []
    for label, folder, meta in runs:
        started = time.perf_counter()
        print(f"Evaluating {label}: {len(history)} one-day histories on {args.device}", flush=True)
        _, scalers, _ = load_scalers(folder / "scalers.json")
        model = KronLSTMFamilySpec().build_model(meta, torch.device(args.device))
        model.load_state_dict(torch.load(folder / "best_model.pt", map_location=args.device, weights_only=True), strict=True)
        model.eval()
        rule = HistoryRule.from_meta(meta)
        if rule is None:
            p.error(f"{label}: only the original masked-history recipe is supported")

        def predict(raw):
            out = []
            for first in range(0, len(raw), args.batch_size):
                x = np.stack([mask_history(w, rule)[0] for w in raw[first:first + args.batch_size]])
                for channel, name in enumerate(("glucose", "basal", "bolus", "carbs")):
                    x[:, :, channel] = scalers[name].transform(x[:, :, channel].reshape(-1, 1)).reshape(x.shape[:2])
                with torch.inference_mode():
                    # Checkpoints trained with announcement channels require a
                    # block tensor even when every future value is withheld.
                    # NaN keeps value AND availability absent; it is not a
                    # zero-valued meal announcement. No future data enters here.
                    tensor = torch.as_tensor(x, dtype=torch.float32, device=args.device)
                    empty = (torch.full((len(x), int(meta['horizon']), 4), float('nan'),
                                        dtype=tensor.dtype, device=tensor.device)
                             if model.announced_channels else None)
                    y = model(tensor, future=empty)
                y = y.detach().float().cpu().numpy()[:, :24]
                out.append(scalers["glucose"].inverse_transform(y.reshape(-1, 1)).reshape(y.shape))
            return np.concatenate(out)

        result, arrays = evaluate(predict, history, truth, subjects)
        result.update(label=label, weights_sha256=digest(folder / "best_model.pt"), windows_sha256=digest(args.windows),
                      window_provenance=window_provenance,
                      checkpoint_bundle_sha256={n: digest(folder / n) for n in
                          ("best_model.pt", "scalers.json", "tuning_meta.json", "best_info.json")},
                      architecture_source_sha256=digest(args.forecasting_repo / "src/kronlstm/model.py"),
                      forecasting_commit=subprocess.check_output(
                          ["git", "-C", str(args.forecasting_repo), "rev-parse", "HEAD"], text=True).strip(),
                      device=args.device, batch_size=args.batch_size, torch_version=torch.__version__,
                      inference_dtype="float32", seconds=time.perf_counter() - started)
        if errors:
            result["paired_mard_vs_first_model"] = bootstrap_difference(errors[0], arrays["per_origin_mard"], subjects)
        errors.append(arrays["per_origin_mard"])
        np.savez_compressed(args.out / f"{label}.npz", **arrays, keys=keys)
        summaries.append(result)
        (args.out / "comparison.json").write_text(json.dumps(summaries, indent=2) + "\n")
        print(f"{label}: strict MARD {result['mard']:.3f}, {result['origins']} origins", flush=True)
        del model
    print(f"Wrote private per-origin predictions and summary to {args.out}")


if __name__ == "__main__":
    main()
