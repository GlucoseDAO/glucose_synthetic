# Realism check `v1`

Synthetic file `data/input/synthetic/w41_sim.parquet` (sha256 `9d6b17bbd5b651aa`), 300 people, against 149 real people sampled from the manifest's `fit` role (seed 42). Computed 2026-10-14T23:21:15Z in 26 s.

| metric | real p10 / median / p90 (people) | synthetic p10 / median / p90 (people) | inside real band |
|---|---|---|---|
| carbs_per_day | 36.6 / 119.2 / 184.9 (103) | 194.2 / 245.2 / 301.7 (300) | **no** (gate) |
| cv | 30.2 / 35.7 / 43.0 (149) | 23.2 / 32.4 / 46.8 (300) | yes (gate) |
| meal_rise | 28.0 / 45.0 / 63.0 (98) | 34.3 / 54.7 / 98.4 (300) | yes (gate) |
| mean_abs_step | 2.9 / 4.1 / 5.4 (148) | 2.9 / 3.5 / 5.2 (300) | yes (gate) |
| mean_glucose | 123.2 / 152.6 / 176.6 (149) | 109.9 / 124.1 / 142.0 (300) | yes (gate) |
| tar_250 | 1.1 / 5.7 / 15.6 (149) | 0.0 / 0.5 / 6.7 (300) | **no** (gate) |
| tbr_70 | 0.7 / 2.3 / 6.4 (149) | 1.5 / 6.0 / 15.3 (300) | yes (gate) |
| tdd | 15.9 / 37.1 / 77.3 (149) | 30.6 / 56.5 / 87.0 (300) | yes (gate) |
| tir_70_180 | 56.9 / 69.7 / 84.8 (149) | 66.0 / 84.1 / 95.3 (300) | yes (gate) |
| autocorr_1h | 0.6 / 0.7 / 0.8 (149) | 0.3 / 0.6 / 0.7 (300) | **no** |
| basal_share | 32.4 / 53.5 / 75.9 (149) | 33.9 / 55.4 / 70.7 (300) | yes |
| boluses_per_day | 3.2 / 7.8 / 62.0 (149) | 3.2 / 3.8 / 5.2 (300) | yes |
| tar_180 | 10.0 / 27.1 / 40.8 (149) | 1.6 / 9.0 / 21.8 (300) | **no** |
| tbr_54 | 0.1 / 0.4 / 1.6 (149) | 0.0 / 1.0 / 5.8 (300) | yes |

**Realism gate: not passed.** The gate is the synthetic median inside the real 10th to 90th percentile band for every metric marked (gate).
