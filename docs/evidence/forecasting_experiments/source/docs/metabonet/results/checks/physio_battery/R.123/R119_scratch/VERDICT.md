# Physiological verdict on the intervention probe

Each cell is pass or fail for one route of one model, read by scripts/physio_verdict.py from the intervention probe's readings (R.79). Sign: a meal raises the forecast at 60 and 120 minutes and a bolus lowers it at 120 minutes, on at least 80 per cent of origins. Dose: the change grows with the size. Size: the change at 120 minutes for 60 g, or its 6 U bolus, as a share of the open-loop teacher's for the population settings; a meal learned from real data is expected well below 1.

| Model | Pair | Route | Sign | Dose | Nothing before it | Change at 120 min, mg/dL | Teacher, mg/dL | Size share |
|---|---|---|---|---|---|---|---|---|
| R119_scratch | additional_masked | carbs announced first step | fail | fail | — | 13.248 | 250.1 | 0.053 |
| R119_scratch | additional_masked | carbs logged at origin | fail | pass | — | 20.093 | 252.33 | 0.08 |
| R119_scratch | additional_masked | carbs logged 30min before | fail | pass | — | 14.001 | 260.58 | 0.054 |
| R119_scratch | additional_masked | bolus at origin | fail | pass | — | -20.289 | -149.83 | 0.135 |
| R119_scratch | additional_masked | bolus 30min before | pass | pass | — | -23.861 | -192.99 | 0.124 |
| R119_scratch | additional_masked | carbs announced in 1h | pass | pass | pass | 14.436 | 171.24 | 0.084 |
| R119_scratch | additional_masked | a meal with its bolus moves less than the meal alone | pass | — | — | — | — | — |
| R119_scratch | test_pair | carbs announced first step | fail | fail | — | 11.273 | 250.1 | 0.045 |
| R119_scratch | test_pair | carbs logged at origin | fail | fail | — | 16.439 | 252.33 | 0.065 |
| R119_scratch | test_pair | carbs logged 30min before | fail | fail | — | 15.188 | 260.58 | 0.058 |
| R119_scratch | test_pair | bolus at origin | fail | pass | — | -20.763 | -149.83 | 0.139 |
| R119_scratch | test_pair | bolus 30min before | pass | pass | — | -25.913 | -192.99 | 0.134 |
| R119_scratch | test_pair | carbs announced in 1h | fail | pass | pass | 10.305 | 171.24 | 0.06 |
| R119_scratch | test_pair | a meal with its bolus moves less than the meal alone | pass | — | — | — | — | — |
