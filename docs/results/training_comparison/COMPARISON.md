# Fresh strict past-only comparison

Completed checkpoint inference on the same frozen 3,013 origins from 88 people. Every call reads 288 past/current steps; all future values are withheld and memory resets at every origin.

The checkpoints were originally trained with carbohydrate announcements; this run withholds them. It includes only origins already logging both event channels. Historical conditional-probe tables use a different protocol and must not be pooled with this run.

| Model | MARD (%) | MAE (mg/dL) | MARD difference vs real [95% CI] | Sign / 4 | Dose / 4 |
|---|---:|---:|---|---:|---:|
| real | 19.246 | 30.20 | +0.000 [+0.000, +0.000] | 2 | 4 |
| synthetic_realval | 23.001 | 33.92 | +3.755 [+3.192, +4.355] | 4 | 3 |
| synthetic_tail | 25.463 | 36.65 | +6.217 [+5.349, +7.145] | 2 | 4 |
| finetune_tail | 19.271 | 30.75 | +0.026 [-0.219, +0.263] | 3 | 3 |
| finetune_realval | 19.614 | 31.16 | +0.368 [+0.127, +0.615] | 1 | 4 |

MARD/MAE equally average endpoints at 30, 60, 90 and 120 minutes. Intervals resample whole people, preserving paired windows (2,000 draws, seed 42). They do not include training-seed uncertainty.

| Model | 60 g carbs at origin | 60 g carbs -30 min | 6 U insulin at origin | 6 U insulin -30 min |
|---|---:|---:|---:|---:|
| real | +21.8 (fail) | +15.7 (pass) | -21.1 (fail) | -23.5 (pass) |
| synthetic_realval | +18.2 (pass) | +33.6 (pass) | -32.5 (pass) | -53.5 (pass) |
| synthetic_tail | +21.7 (fail) | +56.2 (pass) | -31.7 (fail) | -55.5 (pass) |
| finetune_tail | +10.1 (fail) | +15.2 (pass) | -25.4 (pass) | -24.8 (pass) |
| finetune_realval | +17.5 (fail) | +14.1 (pass) | -15.2 (fail) | -17.2 (fail) |

Responses are mean forecast changes in mg/dL at 120 minutes, followed by the sign verdict. Passing requires the correct mean direction and >=80% correct-sign origins; meal responses also need a positive mean at 60 minutes. Dose growth is checked separately.

Model labels: `real` = R.119 scratch; `synthetic_realval` = R.120 pretrain; `synthetic_tail` = R.119 pretrain; `finetune_tail` = R.119 fine-tune; `finetune_realval` = R.120 fine-tune.

![Strict response curves](responses.png)

Full response confidence intervals, checkpoint/input hashes and runtime provenance are in comparison.json. Participant keys and raw arrays remain outside Git.
