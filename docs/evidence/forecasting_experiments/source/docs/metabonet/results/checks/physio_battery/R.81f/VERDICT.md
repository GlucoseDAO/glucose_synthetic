# Physiological verdict on the intervention probe

Each cell is pass or fail for one route of one model, read by scripts/physio_verdict.py from the intervention probe's readings (R.79). Sign: a meal raises the forecast at 60 and 120 minutes and a bolus lowers it at 120 minutes, on at least 80 per cent of origins. Dose: the change grows with the size. Size: the change at 120 minutes for 60 g, or its 6 U bolus, as a share of the open-loop teacher's for the population settings; a meal learned from real data is expected well below 1.

| Model | Pair | Route | Sign | Dose | Nothing before it | Change at 120 min, mg/dL | Teacher, mg/dL | Size share |
|---|---|---|---|---|---|---|---|---|
| R.81f | additional_masked | carbs announced first step | pass | pass | — | 52.992 | 250.1 | 0.212 |
| R.81f | additional_masked | carbs logged at origin | pass | pass | — | 22.602 | 252.33 | 0.09 |
| R.81f | additional_masked | carbs logged 30min before | fail | pass | — | 9.059 | 260.58 | 0.035 |
| R.81f | additional_masked | bolus at origin | fail | pass | — | -17.811 | -149.83 | 0.119 |
| R.81f | additional_masked | bolus 30min before | fail | pass | — | -11.663 | -192.99 | 0.06 |
| R.81f | additional_masked | carbs announced in 1h | pass | pass | pass | 40.028 | 171.24 | 0.234 |
| R.81f | additional_masked | a meal with its bolus moves less than the meal alone | pass | — | — | — | — | — |
| R.81f | test_pair | carbs announced first step | pass | pass | — | 48.915 | 250.1 | 0.196 |
| R.81f | test_pair | carbs logged at origin | pass | pass | — | 18.392 | 252.33 | 0.073 |
| R.81f | test_pair | carbs logged 30min before | pass | pass | — | 9.812 | 260.58 | 0.038 |
| R.81f | test_pair | bolus at origin | pass | pass | — | -35.394 | -149.83 | 0.236 |
| R.81f | test_pair | bolus 30min before | fail | pass | — | -21.271 | -192.99 | 0.11 |
| R.81f | test_pair | carbs announced in 1h | pass | pass | pass | 37.713 | 171.24 | 0.22 |
| R.81f | test_pair | a meal with its bolus moves less than the meal alone | fail | — | — | — | — | — |
