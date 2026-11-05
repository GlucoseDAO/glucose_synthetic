# Reproduced Milestone 9 evidence

Verified 169 source files against the import manifest. Recomputed every selected sign/dose/offset verdict and checked it against the archived verdict.

**Evidence replay, not fresh inference.** Response measurements below came from conditional forecasts with announced carbohydrates retained. Strict MARD was evaluated separately with announcements withheld. Accuracy uses the selected-checkpoint monitoring CSV when available; the probe's own withheld MARD is also preserved in comparison.json. These readings differ for some streaming runs and are not silently equated. Aggregate records do not support paired confidence intervals or MAE.

## One-day window models

iLet: 3,173 origins from 88 people. Monitoring benchmark, not an untouched final test.

| Model | Strict MARD (%) | Sign checks / 4 | Dose checks / 4 | Carbs at origin | Carbs -30 min | Insulin at origin | Insulin -30 min |
|---|---:|---:|---:|---:|---:|---:|---:|
| R119_scratch: Real only | 19.265 | 1 | 4 | +20.1 | +14.0 | -20.3 | -23.9 |
| R119_pretrain: Synthetic pretrain | 25.468 | 2 | 4 | +23.7 | +58.0 | -27.0 | -50.9 |
| R119_finetune: Synthetic -> real | 19.300 | 2 | 3 | +8.5 | +12.6 | -24.4 | -24.6 |
| R120_pretrain: Synthetic, real-val selection | 22.943 | 4 | 3 | +17.9 | +35.0 | -30.0 | -50.1 |
| R120_finetune: Real-val pretrain -> real | 19.635 | 1 | 4 | +16.0 | +11.8 | -15.5 | -18.3 |
| R122_pretrain: Masked synthetic pretrain | 24.070 | 3 | 2 | +28.0 | +24.9 | +1.0 | -24.3 |
| R122_finetune: Masked synthetic -> real | 19.322 | 2 | 2 | +0.7 | +6.9 | -24.0 | -17.8 |

Responses are mean forecast changes at 120 minutes in mg/dL for 60 g carbs or 6 U insulin. Positive carbs / negative insulin is the expected direction. A correct mean alone does not pass the sign rule: at least 80% of origins must have the correct sign.

## Streaming models (separate comparison)

iLet: 3,173 origins from 88 people. Monitoring benchmark, not an untouched final test.

| Model | Strict MARD (%) | Sign checks / 4 | Dose checks / 4 | Carbs at origin | Carbs -30 min | Insulin at origin | Insulin -30 min |
|---|---:|---:|---:|---:|---:|---:|---:|
| R80_real_physio: Real + physiological loss | 18.428 | 2 | 2 | +9.0 | +2.3 | -24.1 | -27.9 |
| R124_pretrain: Synthetic, ordinary loss | 24.127 | 3 | 4 | +28.8 | +63.3 | -18.9 | -39.7 |
| R124_finetune: Ordinary pretrain -> real physio | 18.480 | 2 | 2 | +16.4 | +11.3 | -22.0 | -22.6 |
| R125_pretrain: Synthetic + physiological loss | 22.020 | 3 | 4 | +5.1 | +13.0 | -22.4 | -38.9 |
| R125_finetune: Physio pretrain -> real physio | 18.587 | 2 | 3 | +10.7 | +10.3 | -21.2 | -23.0 |

Responses are mean forecast changes at 120 minutes in mg/dL for 60 g carbs or 6 U insulin. Positive carbs / negative insulin is the expected direction. A correct mean alone does not pass the sign rule: at least 80% of origins must have the correct sign.

## Interpretation

The one-day synthetic pretrains improve selected history-event responses over scratch. Fine-tuning can weaken or erase those responses. The matched R119 fine-tune has worse strict MARD than scratch (19.300 vs 19.265); synthetic pretraining has not demonstrated an accuracy gain.

The streaming physiological pretrain improves selected responses relative to the ordinary synthetic pretrain. Real-data physiological loss is also effective. Neither synthetic fine-tune beats the real-data physiological control on strict MARD. These observations do not establish that synthetic data is necessary, or that a larger response is more clinically accurate.

Livia's results are included in comparison.json and comparison.csv as a separate single-person check. Insulin-speed settings differ across historical recipes; do not pool those bolus results.

See [methods](../../physiology_review/METHODS.md) and [artifact verification](../../physiology_review/ARTIFACTS.md) for limitations and fresh-run requirements.
