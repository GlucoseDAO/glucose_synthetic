#!/usr/bin/env python3
"""Copy real training-person holes onto the yearly simulated parquet.

The simulated file is a complete 5-minute grid. This writes a second parquet in which each
simulated person has been paired with a real training person and given that person's glucose
holes, basal holes and carbohydrate and bolus logging rate. The profile JSON records the
measured shares and the shares actually written.

    uv run python scripts/mask_synthetic_like_real.py \
        --real data/input/metabonet/train.parquet \
        --sim data/input/synthetic/yearly_intermediate_combined.parquet \
        --out data/output/runs/metabonet/R.122/yearly_intermediate_real_missing.parquet \
        --profile data/output/runs/metabonet/R.122/mask_profile.json
"""
from __future__ import annotations

from pathlib import Path

import typer

from synthetic.missingness import write_masked

app = typer.Typer(add_completion=False)


@app.command()
def main(
    real: Path = typer.Option(..., help="Real MetaboNet train parquet the holes are measured on."),
    sim: Path = typer.Option(..., help="Complete simulated parquet the holes are painted onto."),
    out: Path = typer.Option(..., help="Masked parquet to write. An existing file is replaced."),
    profile: Path = typer.Option(..., help="JSON file of the measured and applied shares."),
    seed: int = typer.Option(42, help="Seed for pairing people and placing holes."),
) -> None:
    payload = write_masked(real, sim, out, profile, seed)
    applied = payload["applied"]
    assert isinstance(applied, dict)
    rows = int(applied["rows"])
    print(f"donors {payload['donors']}  real rows {payload['real_rows']}")
    print(
        "row-weighted shares:"
        f" never logs carbs {float(payload['row_weighted_never_carb_share']):.3f},"
        f" never logs bolus {float(payload['row_weighted_never_bolus_share']):.3f},"
        f" glucose hole {float(payload['row_weighted_glucose_missing_share']):.3f},"
        f" basal hole {float(payload['row_weighted_basal_missing_share']):.3f}"
    )
    print(
        f"applied on {applied['people']} people, {rows} rows:"
        f" glucose null {int(applied['cgm_null']) / rows:.3f},"
        f" basal null {int(applied['basal_null']) / rows:.3f},"
        f" carb events removed leaving {applied['people_without_carbs']} people with none,"
        f" bolus events removed leaving {applied['people_without_bolus']} people with none"
    )
    print(payload["note"])
    print(f"wrote {out}")
    print(f"wrote {profile}")


if __name__ == "__main__":
    app()
