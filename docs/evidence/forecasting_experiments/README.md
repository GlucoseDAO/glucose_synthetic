# Frozen forecasting experiment evidence

The bundle now lives under `docs/evidence/forecasting_experiments/`. The frozen import
manifest retains its original `evidence/milestone9/` locators; the evidence
reader resolves both prefixes without changing source records or hashes.

This bundle contains 169 experiment files copied from the forecasting project.
[IMPORT_MANIFEST.json](IMPORT_MANIFEST.json) gives source paths, source commit,
worktree status, byte counts and SHA-256 hashes. `source/` preserves original
relative paths. Hashes establish integrity of this snapshot, not independent
validation of the original experiments.

The source was not clean: two explanatory documents contained local changes.
Their exact status is recorded; they are supporting interpretations rather than
the primary numeric evidence. Raw probe JSON, selected-checkpoint accuracy CSVs,
run metadata and verdict JSON are the primary records.

The bundle contains no model weights or participant-level records. Historical
documents may contain original paths and commands that do not run from this repo.
They remain historical evidence. Follow the [current review guide](../../physiology_review/README.md)
for maintained commands and limitations.

```powershell
uv run python -m synthetic.milestone9
```

This independently replays the aggregate verdicts and regenerates the report
tables. It does not rerun model inference or add announced-future inputs to this
repository. Original recipe implementations remain referenced by source hash.

