# Physiological verdict on the intervention probe

Each cell is pass or fail for one route of one model, read by scripts/physio_verdict.py from the intervention probe's readings (R.79). Sign: a meal raises the forecast at 60 and 120 minutes and a bolus lowers it at 120 minutes, on at least 80 per cent of origins. Dose: the change grows with the size. Size: the change at 120 minutes for 60 g, or its 6 U bolus, as a share of the open-loop teacher's for the population settings; a meal learned from real data is expected well below 1.

| Model | Pair | Route | Sign | Dose | Nothing before it | Change at 120 min, mg/dL | Teacher, mg/dL | Size share |
|---|---|---|---|---|---|---|---|---|
| R122_finetune | additional_masked | carbs announced first step | fail | fail | — | -6.667 | 250.1 | -0.027 |
| R122_finetune | additional_masked | carbs logged at origin | fail | fail | — | 0.658 | 252.33 | 0.003 |
| R122_finetune | additional_masked | carbs logged 30min before | fail | fail | — | 6.864 | 260.58 | 0.026 |
| R122_finetune | additional_masked | bolus at origin | pass | pass | — | -23.962 | -149.83 | 0.16 |
| R122_finetune | additional_masked | bolus 30min before | pass | pass | — | -17.75 | -192.99 | 0.092 |
| R122_finetune | additional_masked | carbs announced in 1h | pass | pass | pass | 9.515 | 171.24 | 0.056 |
| R122_finetune | additional_masked | a meal with its bolus moves less than the meal alone | fail | — | — | — | — | — |
| R122_finetune | test_pair | carbs announced first step | fail | fail | — | -11.641 | 250.1 | -0.047 |
| R122_finetune | test_pair | carbs logged at origin | fail | fail | — | -5.084 | 252.33 | -0.02 |
| R122_finetune | test_pair | carbs logged 30min before | fail | fail | — | 5.509 | 260.58 | 0.021 |
| R122_finetune | test_pair | bolus at origin | pass | pass | — | -27.985 | -149.83 | 0.187 |
| R122_finetune | test_pair | bolus 30min before | pass | pass | — | -18.726 | -192.99 | 0.097 |
| R122_finetune | test_pair | carbs announced in 1h | fail | fail | pass | 6.254 | 171.24 | 0.037 |
| R122_finetune | test_pair | a meal with its bolus moves less than the meal alone | fail | — | — | — | — | — |
