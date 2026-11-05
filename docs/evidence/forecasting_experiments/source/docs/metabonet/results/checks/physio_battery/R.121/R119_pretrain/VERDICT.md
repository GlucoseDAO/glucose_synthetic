# Physiological verdict on the intervention probe

Each cell is pass or fail for one route of one model, read by scripts/physio_verdict.py from the intervention probe's readings (R.79). Sign: a meal raises the forecast at 60 and 120 minutes and a bolus lowers it at 120 minutes, on at least 80 per cent of origins. Dose: the change grows with the size. Size: the change at 120 minutes for 60 g, or its 6 U bolus, as a share of the open-loop teacher's for the population settings; a meal learned from real data is expected well below 1.

| Model | Pair | Route | Sign | Dose | Nothing before it | Change at 120 min, mg/dL | Teacher, mg/dL | Size share |
|---|---|---|---|---|---|---|---|---|
| R119_pretrain | additional_masked | carbs announced first step | fail | pass | — | 16.632 | 250.1 | 0.067 |
| R119_pretrain | additional_masked | carbs logged at origin | fail | pass | — | 23.67 | 252.33 | 0.094 |
| R119_pretrain | additional_masked | carbs logged 30min before | pass | pass | — | 58.028 | 260.58 | 0.223 |
| R119_pretrain | additional_masked | bolus at origin | fail | pass | — | -27.025 | -149.83 | 0.18 |
| R119_pretrain | additional_masked | bolus 30min before | pass | pass | — | -50.867 | -192.99 | 0.264 |
| R119_pretrain | additional_masked | carbs announced in 1h | pass | pass | fail | 35.166 | 171.24 | 0.205 |
| R119_pretrain | additional_masked | a meal with its bolus moves less than the meal alone | pass | — | — | — | — | — |
| R119_pretrain | test_pair | carbs announced first step | fail | pass | — | 21.259 | 250.1 | 0.085 |
| R119_pretrain | test_pair | carbs logged at origin | fail | fail | — | 22.966 | 252.33 | 0.091 |
| R119_pretrain | test_pair | carbs logged 30min before | pass | pass | — | 60.533 | 260.58 | 0.232 |
| R119_pretrain | test_pair | bolus at origin | fail | pass | — | -19.291 | -149.83 | 0.129 |
| R119_pretrain | test_pair | bolus 30min before | pass | pass | — | -46.926 | -192.99 | 0.243 |
| R119_pretrain | test_pair | carbs announced in 1h | pass | pass | fail | 27.341 | 171.24 | 0.16 |
| R119_pretrain | test_pair | a meal with its bolus moves less than the meal alone | pass | — | — | — | — | — |
