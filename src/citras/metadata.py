"""Origin-time patient metadata, outside CITRAS's temporal normalization.

The encoder is fitted on the saved training windows only. Its vocabulary and
numeric scales travel in tuning_meta.json, so submission uses the same mapping.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import polars as pl
import torch
from torch import nn

NUMERIC = ("age", "height", "weight", "age_of_diagnosis")
DELIVERY = (
    "insulin_delivery_modality", "insulin_delivery_device",
    "insulin_delivery_algorithm", "insulin_type_basal", "insulin_type_bolus",
    "cgm_device",
)
PERSONAL = (*NUMERIC, "gender", "ethnicity")
CATEGORICAL = (*DELIVERY, "gender", "ethnicity")
METADATA_COLUMNS = (*NUMERIC, *CATEGORICAL)
GROUPS = {"none": (), "delivery": DELIVERY, "personal": PERSONAL,
          "all": METADATA_COLUMNS}
KEYS = ["source_file", "id"]


def metadata_timeline(raw: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame:
    """Retain changes in last-known metadata, without looking past any date.

Missing columns remain missing. Duplicate timestamps use the last non-null
metadata value. Neither interpolation nor backward filling is permitted.
"""
    lf = raw.lazy() if isinstance(raw, pl.DataFrame) else raw
    names = lf.collect_schema().names()
    exprs = [pl.col("source_file").cast(pl.String), pl.col("id").cast(pl.String),
             pl.col("date").cast(pl.Datetime("us"))]
    for name in METADATA_COLUMNS:
        dtype = pl.Float32 if name in NUMERIC else pl.String
        value = (pl.col(name).cast(dtype, strict=False) if name in names
                 else pl.lit(None, dtype=dtype))
        if name in NUMERIC:
            value = pl.when(value.is_finite()).then(value).otherwise(None)
        exprs.append(value.alias(name))
    lf = lf.select(exprs).sort([*KEYS, "date"])
    # RLE first: repeated metadata accounts for nearly every source row. This
    # avoids building a group per timestamp over the entire original corpus.
    changed = pl.any_horizontal([
        ~pl.col(c).eq_missing(pl.col(c).shift().over(KEYS)) for c in METADATA_COLUMNS
    ]) | pl.col("date").shift().over(KEYS).is_null()
    lf = lf.with_columns([pl.col(c).forward_fill().over(KEYS) for c in METADATA_COLUMNS])
    return (lf.filter(changed).group_by([*KEYS, "date"], maintain_order=True)
            .agg([pl.col(c).drop_nulls().last().alias(c) for c in METADATA_COLUMNS])
            .sort([*KEYS, "date"]).collect(engine="streaming"))


def metadata_at_origins(timeline: pl.DataFrame, origins: pl.DataFrame) -> pl.DataFrame:
    """As-of join in the caller's original order, using composite patient keys."""
    left = origins.select(*KEYS, "date").with_row_index("_order").with_columns(
        pl.col("id").cast(pl.String), pl.col("source_file").cast(pl.String),
        pl.col("date").cast(pl.Datetime("us")),
    ).sort([*KEYS, "date"])
    return (left.join_asof(timeline, on="date", by=KEYS, strategy="backward",
                          check_sortedness=False)
            .sort("_order").select(METADATA_COLUMNS))


def fit_encoder(frame: pl.DataFrame, group: str) -> dict[str, Any]:
    if group not in GROUPS:
        raise ValueError(f"metadata group must be one of {tuple(GROUPS)}, got {group!r}")
    fields = []
    for name in GROUPS[group]:
        s = frame[name]
        if name in NUMERIC:
            vals = s.cast(pl.Float64).to_numpy()
            vals = vals[np.isfinite(vals)]
            center = float(np.median(vals)) if len(vals) else 0.0
            scale = float(np.std(vals)) if len(vals) else 1.0
            fields.append({"name": name, "kind": "numeric", "center": center,
                           "scale": max(scale, 1.0)})
        else:
            levels = sorted(s.drop_nulls().cast(pl.String).unique().to_list())
            fields.append({"name": name, "kind": "categorical", "levels": levels})
    return {"version": 1, "group": group, "fields": fields}


def encode_metadata(frame: pl.DataFrame, schema: Mapping[str, Any]) -> np.ndarray:
    arrays = []
    active = set(schema.get("active_fields", [f["name"] for f in schema["fields"]]))
    for field in schema["fields"]:
        name = field["name"]
        s = (frame[name] if name in frame.columns and name in active
             else pl.Series(name, [None] * len(frame)))
        if field["kind"] == "numeric":
            raw = s.cast(pl.Float32).to_numpy()
            present = np.isfinite(raw)
            values = np.where(present, (raw - field["center"]) / field["scale"], 0)
            arrays.extend([values, present.astype(np.float32)])
        else:
            # 0 means missing, 1 means unseen, 2 onward are fit-only categories.
            mapping = {level: i + 2 for i, level in enumerate(field["levels"])}
            arrays.append(np.array([0 if x is None else mapping.get(str(x), 1)
                                    for x in s.to_list()], dtype=np.float32))
    return (np.column_stack(arrays).astype(np.float32) if arrays
            else np.empty((len(frame), 0), dtype=np.float32))


class MetadataHead(nn.Module):
    """A small nonlinear correction conditioned on metadata and the forecast.

Zero initialization of the output preserves every pretrained prediction at
step zero. The branch can change the trajectory, not just a patient offset.
"""
    def __init__(self, schema: Mapping[str, Any], horizon: int) -> None:
        super().__init__()
        self.fields = schema["fields"]
        self.embeddings = nn.ModuleDict({
            f["name"]: nn.Embedding(len(f["levels"]) + 2, 8)
            for f in self.fields if f["kind"] == "categorical"
        })
        width = sum(2 if f["kind"] == "numeric" else 8 for f in self.fields)
        self.input_width = sum(2 if f["kind"] == "numeric" else 1 for f in self.fields)
        self.net = nn.Sequential(nn.Linear(width + horizon + 1, 64), nn.SiLU(),
                                 nn.Linear(64, horizon))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, metadata: torch.Tensor, prediction: torch.Tensor,
                last_glucose: torch.Tensor) -> torch.Tensor:
        if metadata.shape[-1] != self.input_width:
            raise ValueError("CITRAS metadata width disagrees with its saved encoder")
        parts, offset = [], 0
        for field in self.fields:
            if field["kind"] == "numeric":
                parts.append(metadata[:, offset:offset + 2])
                offset += 2
            else:
                parts.append(self.embeddings[field["name"]](metadata[:, offset].long()))
                offset += 1
        inputs = torch.cat([*parts, prediction / 100.0, last_glucose / 100.0], dim=-1)
        return self.net(inputs)
