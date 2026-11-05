# Physiological response review guide

The [two-page DOCX](../../temp_docs/Milestone_9_Report.docx) is the submission
report. It follows the supplied previous-report structure and compares only the
selected synthetic checkpoint with default KronLSTM. The
[full Markdown report](../research/SYNTHETIC_MODELING.md) preserves the complete research record.

## One public physiological test

```powershell
uv run --group kronlstm-windows python scripts/review_physiology.py
```

No model-selection arguments are needed. This command performs fresh GPU
inference for exactly two pinned checkpoints and publishes the comparison.
It does not silently reuse cached scientific results.

| Role | Selected checkpoint | Weight SHA256 prefix |
|---|---|---|
| Default KronLSTM | R.119 scratch, 288-step history | `99a95b63a630` |
| Synthetic pretrained KronLSTM | R.120 pretrain, 288-step history | `29912d05ac55` |

R.120 was selected after the research comparison for its strongest four-route
sign result among the evaluated one-day synthetic checkpoints. It uses ordinary
forecast loss; it must not be described as a physiological-consistency-loss run.

The test uses the frozen 3,013 origins from 88 people that already log both event
channels. It adds carbohydrate/insulin events at the origin or 30 minutes earlier,
tests direction and dose growth, and retains all four routes. Forecasts read only
288 past/current steps, with memory reset at each origin. An all-NaN decoder block
keeps every future value and availability flag absent in announcement-trained
architectures. Accuracy is reported alongside response consistency.

## Prepared review environment

The single command assumes these supplied resources are present:

- The selected bundle ZIP at `temp/archives/kronlstm_selected_bundles.zip`, or its extracted files under
  `data/cache/forecasting_checkpoints/data/output/runs/metabonet/`. Missing selected
  files are extracted automatically from the ZIP and checked against pinned hashes.
- Frozen real evaluation windows at `data/processed/physiology_review/windows.npz`.
  Their expected hash and cohort are recorded in [PUBLIC_TEST.json](PROTOCOL.json).
- The original forecasting runtime in the sibling `glucose_forecasting_metabonet`
  checkout. Use `--reference-repo PATH` if located elsewhere. Its architecture hash
  is checked before inference; no source files there are edited.
- A compatible CUDA GPU. The verified Windows stack is PyTorch 2.10.0+cu128,
  Windows Triton 3.6.0.post26, einops 0.8.2 and an RTX 3060 Laptop GPU. The optional
  dependency group and lockfile pin this setup. Compilation needs normal Windows
  temporary-directory permissions.

These are explicit model/data dependencies, not artifacts bundled into Git.
The [receipt record](ARTIFACTS.md) documents their local verification.
The synthetic training parquet is not needed for checkpoint evaluation; neither
is the missingness training dataset.

## Outputs

The public command writes only the two-model review to:

- [COMPARISON.md](../results/physiological_response/COMPARISON.md)
- [comparison.csv](../results/physiological_response/comparison.csv)
- [comparison.json](../results/physiological_response/comparison.json)
- `docs/results/physiological_response/responses.png`

Private origin keys and predictions stay under ignored
`data/output/physiology_review/two_checkpoint/`. The public JSON records checkpoint/input
hashes and descriptive paired person-bootstrap intervals (2,000 draws, seed 42).
The short report foregrounds the four-route sign improvement while disclosing the
accuracy tradeoff. Endpoint checks do not establish clinical treatment effects
or correctness throughout the full trajectory.

Historical multi-model comparisons and their reproduction helpers remain in the
[full analysis](../research/SYNTHETIC_MODELING.md), [method](METHODS.md), [migration record](../research/PROVENANCE.md)
and [validation record](VALIDATION.md). They are research evidence, not additional
public review tests.
