# Received server artifacts - 5 November 2026

The supplied archive and local yearly datasets provide all required files for
the planned main comparison. No additional server files are currently requested.
The missingness training dataset is optional: even the R.122 trained checkpoints
can be evaluated without it.

## Verification completed

- `kronlstm_selected_bundles.zip`: 111 files; all ZIP CRC checks passed.
  All 110 payload files listed in the transfer manifest match its byte counts
  and SHA-256 hashes. The remaining file is the manifest itself.
- Twelve checkpoint bundles each contain `best_model.pt`, `scalers.json`,
  `tuning_meta.json`, `best_info.json` and `config.json`.
- All twelve weight hashes match the archived selected-checkpoint accuracy
  records: R.119 scratch/pretrain/fine-tune; R.120 pretrain/fine-tune;
  R.122 pretrain/fine-tune; R.124 and R.125 pretrain/fine-tune; and the frozen
  R.80 real-data physiological-loss control.
- Clean-span data and supplementary per-origin arrays for older physiological
  controls are included. Synthetic-model paired outputs can be regenerated.
- The combined yearly parquet matches both the local metadata and server
  transfer manifest, with SHA-256
  `776c4aeb856152152ee135aee3ca353ce7bd4f4a1089ce9e803a119c8089a411`.
- All four Hovorka/Padova component parquets match the published dataset hashes.

## Local locations

The archive was safely extracted under `data/cache/forecasting_checkpoints/`, preserving
original relative paths. Detailed checks are saved there in `RECEIVED_AUDIT.json`
and `BUNDLE_AUDIT.json`. No different existing files were overwritten. The archive,
weights and private data remain ignored by Git.

Training data remain under `data/output/yearly_intermediate_v1/`, including
`yearly_intermediate_combined.parquet`. The strict real evaluation export is
`data/processed/physiology_review/windows.npz`.

## Working runtime and completed inference

The runtime is now installed and tested: Windows Triton 3.6.0.post26,
einops 0.8.2, PyTorch 2.10.0+cu128 and RTX 3060 Laptop GPU. Both the real-data
control and synthetic pretrain passed an eight-origin, full-probe smoke test.
The full five-model comparison completed on the 3,013 strict histories; see the
[fresh results](../results/training_comparison/COMPARISON.md). The runtime is pinned
in the optional `kronlstm-windows` dependency group and lockfile.
Seven retrieved checkpoints are original one-day models; the five streaming
models remain a separate comparison.

The report now includes the fresh run alongside historical conditional
measurements. No mathematical approximation or replacement recurrence was needed.
