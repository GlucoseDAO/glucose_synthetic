# Physiological verdict on the intervention probe

Each cell is pass or fail for one route of one model, read by scripts/physio_verdict.py from the intervention probe's readings (R.79). Sign: a meal raises the forecast at 60 and 120 minutes and a bolus lowers it at 120 minutes, on at least 80 per cent of origins. Dose: the change grows with the size. Size: the change at 120 minutes for 60 g, or its 6 U bolus, as a share of the open-loop teacher's for the population settings; a meal learned from real data is expected well below 1.

| Model | Pair | Route | Sign | Dose | Nothing before it | Change at 120 min, mg/dL | Teacher, mg/dL | Size share |
|---|---|---|---|---|---|---|---|---|
| R.124_finetune | additional_masked | carbs announced first step | pass | pass | — | 42.868 | 250.1 | 0.171 |
| R.124_finetune | additional_masked | carbs logged at origin | fail | fail | — | 16.412 | 252.33 | 0.065 |
| R.124_finetune | additional_masked | carbs logged 30min before | fail | fail | — | 11.335 | 260.58 | 0.043 |
| R.124_finetune | additional_masked | bolus at origin | pass | pass | — | -22.015 | -149.83 | 0.147 |
| R.124_finetune | additional_masked | bolus 30min before | pass | pass | — | -22.589 | -192.99 | 0.117 |
| R.124_finetune | additional_masked | carbs announced in 1h | pass | pass | pass | 38.571 | 171.24 | 0.225 |
| R.124_finetune | additional_masked | bolus planned first step | pass | pass | — | -74.822 | -141.92 | 0.527 |
| R.124_finetune | additional_masked | a meal with its bolus moves less than the meal alone | pass | — | — | — | — | — |
| R.124_finetune | test_pair | carbs announced first step | pass | pass | — | 42.171 | 250.1 | 0.169 |
| R.124_finetune | test_pair | carbs logged at origin | fail | fail | — | 9.794 | 252.33 | 0.039 |
| R.124_finetune | test_pair | carbs logged 30min before | pass | fail | — | 13.214 | 260.58 | 0.051 |
| R.124_finetune | test_pair | bolus at origin | pass | pass | — | -30.774 | -149.83 | 0.205 |
| R.124_finetune | test_pair | bolus 30min before | pass | pass | — | -23.39 | -192.99 | 0.121 |
| R.124_finetune | test_pair | carbs announced in 1h | pass | pass | pass | 36.645 | 171.24 | 0.214 |
| R.124_finetune | test_pair | bolus planned first step | pass | pass | — | -77.587 | -141.92 | 0.547 |
| R.124_finetune | test_pair | a meal with its bolus moves less than the meal alone | fail | — | — | — | — | — |
