# Synthetic experiment migration record

The forecasting repository was read without edits. Its commit at import was
`32326279defbf68ad5832d8295c1c6773fe8cf26`.
The exact [import manifest](../evidence/forecasting_experiments/IMPORT_MANIFEST.json) records
169 copied files, byte counts and SHA-256 hashes. It also records the dirty source
worktree: `PHYSIOLOGICAL_RESPONSE.md` was modified and
`SYNTHETIC_PHYSIOLOGICAL_PRETRAIN.md` was untracked. Their imported bytes are a
worktree snapshot and are not claimed to be in that commit.

## Included

| Evidence | Original relative location |
|---|---|
| W41 full-data and limited-data synthetic/model-channel experiments | `docs/metabonet/results/synthetic/` |
| One-day pretraining, fine-tuning and matched scratch control | `docs/metabonet/results/checks/R.119/`, `R.120/` |
| Real-pattern missingness experiment | `docs/metabonet/results/checks/R.122/` |
| Ordinary and physiological streaming pretraining/fine-tuning | `docs/metabonet/results/checks/R.124/`, `R.125/` |
| Real-data physiological controls | `docs/metabonet/results/checks/R.80/`, `R.81/` where present |
| Raw response JSON, clean-span summaries and full historical verdicts | `docs/metabonet/results/checks/physio_battery/R.121/` through `R.125/`, `R.80f/`, `R.81f/` |
| Original explanatory documents | `docs/metabonet/models/PHYSIOLOGICAL_RESPONSE.md`, `SYNTHETIC_PHYSIOLOGICAL_PRETRAIN.md` |
| Missing-record evaluation context | `docs/metabonet/data/MASKED_SIMULATION.md` |

All paths above are preserved beneath `docs/evidence/forecasting_experiments/source/`. Historical
documents are immutable evidence and may refer to original paths absent here.
Use this repository's review guide for current runnable commands.

## Integration choices

The generator, physiological channels/features, realism diagnostics and early
synthetic experiment records already live in this repository. They remain the
maintained implementation; imported historical copies do not overwrite them.
The new `synthetic.milestone9` module provides a standalone CPU evidence replay.

The self-contained real-pattern missingness implementation, its CLI and original
tests were ported to `src/synthetic/missingness.py`,
`scripts/mask_synthetic_like_real.py` and `tests/test_synthetic_missingness.py`.
Only the package import and newline formatting changed. Source/destination hashes
are recorded in [PORTED_CODE.json](../evidence/forecasting_experiments/PORTED_CODE.json).

Original server recipes are referenced by source path and file hash in the import
manifest. Their exact parameter settings are preserved in copied run metadata.
Cluster launchers, submission modules, inpainters and announced-future-covariate
implementations were not imported. Synthetic *masking* in R.122 refers to making
training records sparse; it is documented as a historical experiment, not added
as an inpainting system. Unrelated gap-filling, competition submission and
orchestration experiments are outside Milestone 9's synthetic-generation scope.

Model binaries and private participant-level data were not copied into Git.
They are listed separately in [artifact verification](../physiology_review/ARTIFACTS.md).

## Repeat an import

```powershell
uv run python scripts/import_milestone9_evidence.py --source D:/dev/glucose_forecasting_metabonet
```

Existing evidence with different bytes is rejected, so a later source change
cannot silently replace the frozen report inputs. A newly approved snapshot
needs a separate evidence version and regenerated report.
