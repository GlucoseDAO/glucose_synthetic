# Physiological verdict on the intervention probe

Each cell is pass or fail for one route of one model, read by scripts/physio_verdict.py from the intervention probe's readings (R.79). Sign: a meal raises the forecast at 60 and 120 minutes and a bolus lowers it at 120 minutes, on at least 80 per cent of origins. Dose: the change grows with the size. Size: the change at 120 minutes for 60 g, or its 6 U bolus, as a share of the open-loop teacher's for the population settings; a meal learned from real data is expected well below 1.

| Model | Pair | Route | Sign | Dose | Nothing before it | Change at 120 min, mg/dL | Teacher, mg/dL | Size share |
|---|---|---|---|---|---|---|---|---|
| R.80f | additional_masked | carbs announced first step | pass | pass | — | 44.785 | 250.1 | 0.179 |
| R.80f | additional_masked | carbs logged at origin | fail | fail | — | 9.017 | 252.33 | 0.036 |
| R.80f | additional_masked | carbs logged 30min before | fail | fail | — | 2.262 | 260.58 | 0.009 |
| R.80f | additional_masked | bolus at origin | pass | pass | — | -24.063 | -149.83 | 0.161 |
| R.80f | additional_masked | bolus 30min before | pass | pass | — | -27.928 | -192.99 | 0.145 |
| R.80f | additional_masked | carbs announced in 1h | pass | pass | pass | 38.329 | 171.24 | 0.224 |
| R.80f | additional_masked | bolus planned first step | pass | pass | — | -63.38 | -141.92 | 0.447 |
| R.80f | additional_masked | a meal with its bolus moves less than the meal alone | pass | — | — | — | — | — |
| R.80f | test_pair | carbs announced first step | pass | pass | — | 44.249 | 250.1 | 0.177 |
| R.80f | test_pair | carbs logged at origin | fail | fail | — | 10.018 | 252.33 | 0.04 |
| R.80f | test_pair | carbs logged 30min before | fail | pass | — | 10.807 | 260.58 | 0.041 |
| R.80f | test_pair | bolus at origin | pass | pass | — | -25.682 | -149.83 | 0.171 |
| R.80f | test_pair | bolus 30min before | fail | pass | — | -16.865 | -192.99 | 0.087 |
| R.80f | test_pair | carbs announced in 1h | pass | pass | pass | 35.094 | 171.24 | 0.205 |
| R.80f | test_pair | bolus planned first step | pass | pass | — | -65.642 | -141.92 | 0.463 |
| R.80f | test_pair | a meal with its bolus moves less than the meal alone | fail | — | — | — | — | — |
