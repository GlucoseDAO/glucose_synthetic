# Physiological verdict on the intervention probe

Each cell is pass or fail for one route of one model, read by scripts/physio_verdict.py from the intervention probe's readings (R.79). Sign: a meal raises the forecast at 60 and 120 minutes and a bolus lowers it at 120 minutes, on at least 80 per cent of origins. Dose: the change grows with the size. Size: the change at 120 minutes for 60 g, or its 6 U bolus, as a share of the open-loop teacher's for the population settings; a meal learned from real data is expected well below 1.

| Model | Pair | Route | Sign | Dose | Nothing before it | Change at 120 min, mg/dL | Teacher, mg/dL | Size share |
|---|---|---|---|---|---|---|---|---|
| R.125_finetune | additional_masked | carbs announced first step | pass | pass | — | 71.782 | 250.1 | 0.287 |
| R.125_finetune | additional_masked | carbs logged at origin | fail | pass | — | 10.669 | 252.33 | 0.042 |
| R.125_finetune | additional_masked | carbs logged 30min before | fail | fail | — | 10.283 | 260.58 | 0.039 |
| R.125_finetune | additional_masked | bolus at origin | pass | pass | — | -21.229 | -149.83 | 0.142 |
| R.125_finetune | additional_masked | bolus 30min before | pass | pass | — | -22.986 | -192.99 | 0.119 |
| R.125_finetune | additional_masked | carbs announced in 1h | pass | pass | pass | 56.139 | 171.24 | 0.328 |
| R.125_finetune | additional_masked | bolus planned first step | pass | pass | — | -68.823 | -141.92 | 0.485 |
| R.125_finetune | additional_masked | a meal with its bolus moves less than the meal alone | fail | — | — | — | — | — |
| R.125_finetune | test_pair | carbs announced first step | pass | pass | — | 67.161 | 250.1 | 0.269 |
| R.125_finetune | test_pair | carbs logged at origin | fail | fail | — | 11.211 | 252.33 | 0.044 |
| R.125_finetune | test_pair | carbs logged 30min before | pass | pass | — | 21.257 | 260.58 | 0.082 |
| R.125_finetune | test_pair | bolus at origin | pass | pass | — | -24.327 | -149.83 | 0.162 |
| R.125_finetune | test_pair | bolus 30min before | pass | pass | — | -17.5 | -192.99 | 0.091 |
| R.125_finetune | test_pair | carbs announced in 1h | pass | pass | pass | 48.157 | 171.24 | 0.281 |
| R.125_finetune | test_pair | bolus planned first step | pass | pass | — | -70.252 | -141.92 | 0.495 |
| R.125_finetune | test_pair | a meal with its bolus moves less than the meal alone | fail | — | — | — | — | — |
