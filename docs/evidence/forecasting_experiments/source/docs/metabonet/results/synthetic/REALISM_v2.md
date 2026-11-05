# Realism check `v2`

Synthetic file `data/input/synthetic/w41_sim_v2.parquet` (sha256 `62b9dfbd038868f5`), 500 people, against 149 real people sampled from the manifest's `fit` role (seed 42). Computed 2026-10-15T09:51:13Z in 67 s.

| metric | real p10 / median / p90 (people) | synthetic p10 / median / p90 (people) | inside real band |
|---|---|---|---|
| carbs_per_day | 36.6 / 119.2 / 184.9 (103) | 102.1 / 148.6 / 209.9 (500) | yes (gate) |
| cv | 30.2 / 35.7 / 43.0 (149) | 22.0 / 31.9 / 45.9 (500) | yes (gate) |
| meal_rise | 28.0 / 45.0 / 63.0 (98) | 42.0 / 64.6 / 109.0 (500) | **no** (gate) |
| mean_abs_step | 2.9 / 4.1 / 5.4 (148) | 3.0 / 3.7 / 5.5 (500) | yes (gate) |
| mean_glucose | 123.2 / 152.6 / 176.6 (149) | 122.0 / 137.8 / 168.3 (500) | yes (gate) |
| tar_250 | 1.1 / 5.7 / 15.6 (149) | 0.0 / 1.7 / 11.2 (500) | yes (gate) |
| tbr_70 | 0.7 / 2.3 / 6.4 (149) | 0.3 / 3.2 / 11.0 (500) | yes (gate) |
| tdd | 15.9 / 37.1 / 77.3 (149) | 27.1 / 48.0 / 72.4 (500) | yes (gate) |
| tir_70_180 | 56.9 / 69.7 / 84.8 (149) | 58.5 / 75.5 / 92.7 (500) | yes (gate) |
| autocorr_1h | 0.6 / 0.7 / 0.8 (149) | 0.3 / 0.6 / 0.7 (500) | yes |
| basal_share | 32.4 / 53.5 / 75.9 (149) | 33.1 / 57.3 / 73.0 (500) | yes |
| boluses_per_day | 3.2 / 7.8 / 62.0 (149) | 3.3 / 4.0 / 5.7 (500) | yes |
| tar_180 | 10.0 / 27.1 / 40.8 (149) | 4.8 / 17.8 / 37.4 (500) | yes |
| tbr_54 | 0.1 / 0.4 / 1.6 (149) | 0.0 / 0.4 / 3.4 (500) | yes |

**Realism gate: not passed.** The gate is the synthetic median inside the real 10th to 90th percentile band for every metric marked (gate).
