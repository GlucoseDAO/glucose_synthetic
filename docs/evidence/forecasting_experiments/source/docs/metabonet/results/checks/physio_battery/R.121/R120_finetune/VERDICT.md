# Physiological verdict on the intervention probe

Each cell is pass or fail for one route of one model, read by scripts/physio_verdict.py from the intervention probe's readings (R.79). Sign: a meal raises the forecast at 60 and 120 minutes and a bolus lowers it at 120 minutes, on at least 80 per cent of origins. Dose: the change grows with the size. Size: the change at 120 minutes for 60 g, or its 6 U bolus, as a share of the open-loop teacher's for the population settings; a meal learned from real data is expected well below 1.

| Model | Pair | Route | Sign | Dose | Nothing before it | Change at 120 min, mg/dL | Teacher, mg/dL | Size share |
|---|---|---|---|---|---|---|---|---|
| R120_finetune | additional_masked | carbs announced first step | fail | fail | — | 9.202 | 250.1 | 0.037 |
| R120_finetune | additional_masked | carbs logged at origin | fail | pass | — | 16.034 | 252.33 | 0.064 |
| R120_finetune | additional_masked | carbs logged 30min before | fail | pass | — | 11.799 | 260.58 | 0.045 |
| R120_finetune | additional_masked | bolus at origin | fail | pass | — | -15.458 | -149.83 | 0.103 |
| R120_finetune | additional_masked | bolus 30min before | pass | pass | — | -18.278 | -192.99 | 0.095 |
| R120_finetune | additional_masked | carbs announced in 1h | pass | pass | fail | 18.151 | 171.24 | 0.106 |
| R120_finetune | additional_masked | a meal with its bolus moves less than the meal alone | pass | — | — | — | — | — |
| R120_finetune | test_pair | carbs announced first step | fail | fail | — | 5.582 | 250.1 | 0.022 |
| R120_finetune | test_pair | carbs logged at origin | fail | pass | — | 12.578 | 252.33 | 0.05 |
| R120_finetune | test_pair | carbs logged 30min before | fail | pass | — | 9.422 | 260.58 | 0.036 |
| R120_finetune | test_pair | bolus at origin | fail | pass | — | -19.015 | -149.83 | 0.127 |
| R120_finetune | test_pair | bolus 30min before | fail | pass | — | -19.512 | -192.99 | 0.101 |
| R120_finetune | test_pair | carbs announced in 1h | pass | pass | pass | 13.202 | 171.24 | 0.077 |
| R120_finetune | test_pair | a meal with its bolus moves less than the meal alone | pass | — | — | — | — | — |
