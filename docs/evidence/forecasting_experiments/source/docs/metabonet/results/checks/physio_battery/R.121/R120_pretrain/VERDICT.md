# Physiological verdict on the intervention probe

Each cell is pass or fail for one route of one model, read by scripts/physio_verdict.py from the intervention probe's readings (R.79). Sign: a meal raises the forecast at 60 and 120 minutes and a bolus lowers it at 120 minutes, on at least 80 per cent of origins. Dose: the change grows with the size. Size: the change at 120 minutes for 60 g, or its 6 U bolus, as a share of the open-loop teacher's for the population settings; a meal learned from real data is expected well below 1.

| Model | Pair | Route | Sign | Dose | Nothing before it | Change at 120 min, mg/dL | Teacher, mg/dL | Size share |
|---|---|---|---|---|---|---|---|---|
| R120_pretrain | additional_masked | carbs announced first step | fail | fail | — | -3.257 | 250.1 | -0.013 |
| R120_pretrain | additional_masked | carbs logged at origin | pass | fail | — | 17.887 | 252.33 | 0.071 |
| R120_pretrain | additional_masked | carbs logged 30min before | pass | pass | — | 35.023 | 260.58 | 0.134 |
| R120_pretrain | additional_masked | bolus at origin | pass | pass | — | -30.025 | -149.83 | 0.2 |
| R120_pretrain | additional_masked | bolus 30min before | pass | pass | — | -50.08 | -192.99 | 0.259 |
| R120_pretrain | additional_masked | carbs announced in 1h | pass | pass | fail | 11.831 | 171.24 | 0.069 |
| R120_pretrain | additional_masked | a meal with its bolus moves less than the meal alone | pass | — | — | — | — | — |
| R120_pretrain | test_pair | carbs announced first step | fail | fail | — | -3.312 | 250.1 | -0.013 |
| R120_pretrain | test_pair | carbs logged at origin | fail | fail | — | 18.987 | 252.33 | 0.075 |
| R120_pretrain | test_pair | carbs logged 30min before | pass | pass | — | 37.899 | 260.58 | 0.145 |
| R120_pretrain | test_pair | bolus at origin | pass | pass | — | -31.03 | -149.83 | 0.207 |
| R120_pretrain | test_pair | bolus 30min before | pass | pass | — | -55.72 | -192.99 | 0.289 |
| R120_pretrain | test_pair | carbs announced in 1h | pass | pass | fail | 13.282 | 171.24 | 0.078 |
| R120_pretrain | test_pair | a meal with its bolus moves less than the meal alone | pass | — | — | — | — | — |
