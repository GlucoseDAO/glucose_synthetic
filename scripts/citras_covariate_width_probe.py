#!/usr/bin/env python3
"""Does CITRAS-FM take more than three observed covariates? (smoke test W41, code-item probe)

The model channels of W41 would be extra observed covariates beside basal, bolus and carbs. Our
adapter hard-wires three (``citras.predictor.COVARIATE_CHANNELS``), and the upstream package that
holds the network is not in this repository, so whether the released weights accept a wider
covariate block is a fact to measure, not to assume. This script runs one forward pass of the
pinned public checkpoint on CPU for covariate widths 0, 3, 4 and 7 and writes what happened to
``docs/metabonet/results/synthetic/CITRAS_WIDTH_PROBE.md``. It trains nothing and needs no GPU.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

RESULT = Path(__file__).resolve().parents[1] / "docs" / "synthetic" / "CITRAS_WIDTH_PROBE.md"


def main() -> int:
    from citras.predictor import DEFAULT_CITRAS_REVISION, load_citras_model

    torch.set_num_threads(2)
    began = time.time()
    model = load_citras_model(device="cpu")
    covariate_params = [(n, tuple(p.shape)) for n, p in model.named_parameters()
                        if any(key in n.lower() for key in ("cov", "exo", "channel"))]
    rng = np.random.default_rng(0)
    rows = []
    for width in (0, 3, 4, 7):
        target = torch.tensor(140 + 30 * rng.standard_normal((2, 288, 1)), dtype=torch.float32)
        observed = torch.tensor(rng.standard_normal((2, 288, width)), dtype=torch.float32) if width else None
        try:
            with torch.no_grad():
                median, _ = model.forecast_batch(target, 24, observed_cov=observed, known_cov=None)
            shape = tuple(median.shape)
            ok = bool(torch.isfinite(median).all())
            rows.append((width, "accepted" if ok else "returned non-finite values", f"output {shape}"))
        except Exception as exc:  # the point of the probe is to record any refusal
            rows.append((width, "refused", f"{type(exc).__name__}: {str(exc)[:160]}"))
    lines = [
        "# CITRAS-FM covariate width probe", "",
        f"One forward pass of the public checkpoint (revision `{DEFAULT_CITRAS_REVISION[:8]}`) on CPU, batch of 2, "
        f"288 context steps, 24-step horizon, random covariates. Run {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, "
        f"{time.time() - began:.0f} s.", "",
        "| observed covariates | result | detail |", "|---|---|---|",
        *[f"| {w} | {r} | {d} |" for w, r, d in rows], "",
        "Parameters whose name mentions covariates, exogenous inputs or channels (shape): "
        + (", ".join(f"`{n}` {s}" for n, s in covariate_params[:12]) or "none found"), "",
        "A width that is accepted means the model can read the W41 channels without new weights for the "
        "extra inputs being impossible to load; it does not say they help.",
    ]
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if any(r == "accepted" for _, r, _ in rows) else 3


if __name__ == "__main__":
    raise SystemExit(main())
