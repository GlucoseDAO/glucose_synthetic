# Realism check `v4`

Synthetic file `data/input/synthetic/w41_sim_v4.parquet` (sha256 `dbdacd08e4c502b4`), 200 people, against 149 real people sampled from the manifest's `fit` role (seed 42). Computed 2026-10-23T18:02:40Z in 31 s.

| metric | real p10 / median / p90 (people) | synthetic p10 / median / p90 (people) | inside real band |
|---|---|---|---|
| carbs_per_day | 36.6 / 119.2 / 184.9 (103) | 103.6 / 153.6 / 210.9 (200) | yes (gate) |
| cv | 30.2 / 35.7 / 43.0 (149) | 26.7 / 32.8 / 41.1 (200) | yes (gate) |
| meal_rise | 28.0 / 45.0 / 63.0 (98) | 21.4 / 41.4 / 79.0 (200) | yes (gate) |
| mean_abs_step | 2.9 / 4.1 / 5.4 (148) | 2.9 / 3.5 / 4.3 (200) | yes (gate) |
| mean_glucose | 123.2 / 152.6 / 176.6 (149) | 125.1 / 143.5 / 180.0 (200) | yes (gate) |
| tar_250 | 1.1 / 5.7 / 15.6 (149) | 0.0 / 2.2 / 13.5 (200) | yes (gate) |
| tbr_70 | 0.7 / 2.3 / 6.4 (149) | 0.9 / 3.9 / 9.0 (200) | yes (gate) |
| tdd | 15.9 / 37.1 / 77.3 (149) | 26.0 / 49.4 / 70.4 (200) | yes (gate) |
| tir_70_180 | 56.9 / 69.7 / 84.8 (149) | 49.2 / 70.6 / 87.0 (200) | yes (gate) |
| autocorr_1h | 0.6 / 0.7 / 0.8 (149) | 0.5 / 0.7 / 0.9 (200) | yes |
| basal_share | 32.4 / 53.5 / 75.9 (149) | 37.6 / 52.6 / 64.5 (200) | yes |
| boluses_per_day | 3.2 / 7.8 / 62.0 (149) | 3.6 / 5.7 / 8.3 (200) | yes |
| tar_180 | 10.0 / 27.1 / 40.8 (149) | 7.5 / 24.9 / 49.1 (200) | yes |
| tbr_54 | 0.1 / 0.4 / 1.6 (149) | 0.0 / 0.5 / 1.6 (200) | yes |

**Realism gate: passed.** The gate is the synthetic median inside the real 10th to 90th percentile band for every metric marked (gate).

v4 is the v3 infusion. The only change is that 35% of the insulin a loop delivers above its scheduled basal is recorded as boluses of 2 units (`generator_config_v4.json`). The glucose rows match v3. Basal share moves from 60.2 to 52.6 (real median 53.5) and boluses per day from 3.3 to 5.7 (real median 7.8). The comparison across v1 to v4 is in [DISTRIBUTION.md](DISTRIBUTION.md).
