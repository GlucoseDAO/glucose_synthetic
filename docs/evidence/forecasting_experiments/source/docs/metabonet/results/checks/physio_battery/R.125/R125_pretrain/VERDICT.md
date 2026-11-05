# Physiological verdict on the intervention probe

Each cell is pass or fail for one route of one model, read by scripts/physio_verdict.py from the intervention probe's readings (R.79). Sign: a meal raises the forecast at 60 and 120 minutes and a bolus lowers it at 120 minutes, on at least 80 per cent of origins. Dose: the change grows with the size. Size: the change at 120 minutes for 60 g, or its 6 U bolus, as a share of the open-loop teacher's for the population settings; a meal learned from real data is expected well below 1.

| Model | Pair | Route | Sign | Dose | Nothing before it | Change at 120 min, mg/dL | Teacher, mg/dL | Size share |
|---|---|---|---|---|---|---|---|---|
| R.125_pretrain | additional_masked | carbs announced first step | pass | pass | — | 40.79 | 250.1 | 0.163 |
| R.125_pretrain | additional_masked | carbs logged at origin | fail | pass | — | 5.103 | 252.33 | 0.02 |
| R.125_pretrain | additional_masked | carbs logged 30min before | pass | pass | — | 12.962 | 260.58 | 0.05 |
| R.125_pretrain | additional_masked | bolus at origin | pass | pass | — | -22.427 | -149.83 | 0.15 |
| R.125_pretrain | additional_masked | bolus 30min before | pass | pass | — | -38.92 | -192.99 | 0.202 |
| R.125_pretrain | additional_masked | carbs announced in 1h | pass | pass | pass | 40.32 | 171.24 | 0.235 |
| R.125_pretrain | additional_masked | bolus planned first step | pass | pass | — | -66.31 | -141.92 | 0.467 |
| R.125_pretrain | additional_masked | a meal with its bolus moves less than the meal alone | fail | — | — | — | — | — |
| R.125_pretrain | test_pair | carbs announced first step | pass | pass | — | 36.838 | 250.1 | 0.147 |
| R.125_pretrain | test_pair | carbs logged at origin | fail | pass | — | 4.862 | 252.33 | 0.019 |
| R.125_pretrain | test_pair | carbs logged 30min before | pass | pass | — | 11.826 | 260.58 | 0.045 |
| R.125_pretrain | test_pair | bolus at origin | pass | pass | — | -22.589 | -149.83 | 0.151 |
| R.125_pretrain | test_pair | bolus 30min before | pass | pass | — | -39.65 | -192.99 | 0.205 |
| R.125_pretrain | test_pair | carbs announced in 1h | pass | pass | pass | 39.287 | 171.24 | 0.229 |
| R.125_pretrain | test_pair | bolus planned first step | pass | pass | — | -59.212 | -141.92 | 0.417 |
| R.125_pretrain | test_pair | a meal with its bolus moves less than the meal alone | fail | — | — | — | — | — |
