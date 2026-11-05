# Physiological verdict on the intervention probe

Each cell is pass or fail for one route of one model, read by scripts/physio_verdict.py from the intervention probe's readings (R.79). Sign: a meal raises the forecast at 60 and 120 minutes and a bolus lowers it at 120 minutes, on at least 80 per cent of origins. Dose: the change grows with the size. Size: the change at 120 minutes for 60 g, or its 6 U bolus, as a share of the open-loop teacher's for the population settings; a meal learned from real data is expected well below 1.

| Model | Pair | Route | Sign | Dose | Nothing before it | Change at 120 min, mg/dL | Teacher, mg/dL | Size share |
|---|---|---|---|---|---|---|---|---|
| R.124_pretrain | additional_masked | carbs announced first step | pass | fail | — | 18.927 | 250.1 | 0.076 |
| R.124_pretrain | additional_masked | carbs logged at origin | pass | pass | — | 28.84 | 252.33 | 0.114 |
| R.124_pretrain | additional_masked | carbs logged 30min before | pass | pass | — | 63.337 | 260.58 | 0.243 |
| R.124_pretrain | additional_masked | bolus at origin | fail | pass | — | -18.937 | -149.83 | 0.126 |
| R.124_pretrain | additional_masked | bolus 30min before | pass | pass | — | -39.719 | -192.99 | 0.206 |
| R.124_pretrain | additional_masked | carbs announced in 1h | pass | pass | fail | 26.013 | 171.24 | 0.152 |
| R.124_pretrain | additional_masked | a meal with its bolus moves less than the meal alone | pass | — | — | — | — | — |
| R.124_pretrain | test_pair | carbs announced first step | pass | pass | — | 22.216 | 250.1 | 0.089 |
| R.124_pretrain | test_pair | carbs logged at origin | pass | pass | — | 38.386 | 252.33 | 0.152 |
| R.124_pretrain | test_pair | carbs logged 30min before | pass | pass | — | 91.534 | 260.58 | 0.351 |
| R.124_pretrain | test_pair | bolus at origin | fail | fail | — | 0.892 | -149.83 | -0.006 |
| R.124_pretrain | test_pair | bolus 30min before | fail | pass | — | -23.111 | -192.99 | 0.12 |
| R.124_pretrain | test_pair | carbs announced in 1h | pass | pass | fail | 35.478 | 171.24 | 0.207 |
| R.124_pretrain | test_pair | a meal with its bolus moves less than the meal alone | pass | — | — | — | — | — |
