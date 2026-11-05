# Physiological verdict on the intervention probe

Each cell is pass or fail for one route of one model, read by scripts/physio_verdict.py from the intervention probe's readings (R.79). Sign: a meal raises the forecast at 60 and 120 minutes and a bolus lowers it at 120 minutes, on at least 80 per cent of origins. Dose: the change grows with the size. Size: the change at 120 minutes for 60 g, or its 6 U bolus, as a share of the open-loop teacher's for the population settings; a meal learned from real data is expected well below 1.

| Model | Pair | Route | Sign | Dose | Nothing before it | Change at 120 min, mg/dL | Teacher, mg/dL | Size share |
|---|---|---|---|---|---|---|---|---|
| R119_finetune | additional_masked | carbs announced first step | fail | fail | — | 3.81 | 250.1 | 0.015 |
| R119_finetune | additional_masked | carbs logged at origin | fail | fail | — | 8.486 | 252.33 | 0.034 |
| R119_finetune | additional_masked | carbs logged 30min before | fail | pass | — | 12.639 | 260.58 | 0.049 |
| R119_finetune | additional_masked | bolus at origin | pass | pass | — | -24.392 | -149.83 | 0.163 |
| R119_finetune | additional_masked | bolus 30min before | pass | pass | — | -24.566 | -192.99 | 0.127 |
| R119_finetune | additional_masked | carbs announced in 1h | pass | fail | fail | 11.788 | 171.24 | 0.069 |
| R119_finetune | additional_masked | a meal with its bolus moves less than the meal alone | fail | — | — | — | — | — |
| R119_finetune | test_pair | carbs announced first step | fail | fail | — | 0.288 | 250.1 | 0.001 |
| R119_finetune | test_pair | carbs logged at origin | fail | fail | — | 10.352 | 252.33 | 0.041 |
| R119_finetune | test_pair | carbs logged 30min before | pass | pass | — | 17.411 | 260.58 | 0.067 |
| R119_finetune | test_pair | bolus at origin | pass | pass | — | -29.57 | -149.83 | 0.197 |
| R119_finetune | test_pair | bolus 30min before | pass | pass | — | -24.951 | -192.99 | 0.129 |
| R119_finetune | test_pair | carbs announced in 1h | pass | fail | pass | 8.408 | 171.24 | 0.049 |
| R119_finetune | test_pair | a meal with its bolus moves less than the meal alone | fail | — | — | — | — | — |
