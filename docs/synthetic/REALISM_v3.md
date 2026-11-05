# Realism check `v3`

Synthetic file `data/input/synthetic/w41_sim_v3.parquet` (sha256 `3c9ddc45f556cad5`), 200 people, against 149 real people sampled from the manifest's `fit` role (seed 42). Computed 2026-10-23T16:11:40Z in 38 s.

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
| basal_share | 32.4 / 53.5 / 75.9 (149) | 39.5 / 60.2 / 81.5 (200) | yes |
| boluses_per_day | 3.2 / 7.8 / 62.0 (149) | 2.4 / 3.3 / 4.8 (200) | yes |
| tar_180 | 10.0 / 27.1 / 40.8 (149) | 7.5 / 24.9 / 49.1 (200) | yes |
| tbr_54 | 0.1 / 0.4 / 1.6 (149) | 0.0 / 0.5 / 1.6 (200) | yes |

**Realism gate: passed.** The gate is the synthetic median inside the real 10th to 90th percentile band for every metric marked (gate).

The cohort is 200 people for 10 days, seed 42, from `generator_config_v3.json`. v2, on 500 people, failed this gate on meal rise alone (median 64.6, real band 28 to 63). v3 meal rise is 41.4, against a real median of 45.

## What changed, and why

Three knobs differ from v2. Everything else is the v2 file.

| Knob | v2 | v3 | Why |
|---|---|---|---|
| `gut_scale` | 1 (published gut) | 0.55 | Slows absorption and both gastric-emptying rates together |
| `egp_circadian` | 0 (constant production) | 0.45 | A 24-hour sine on endogenous glucose production, peaking at 06:00 |
| `miss_bolus_prob` | 0.03 to 0.16 | 0.20 to 0.45 | Keeps time above 250 inside the band once peaks are slower |

`gut_scale` multiplies `kabs`, `kmax` and `kmin` by the same factor, so the shape of emptying is the published one and the meal takes longer to appear. Searches that only moved meal size, bolus timing and dose size were not used. Those move the peak and the daily mean in the same direction, and v2 had already spent that trade.

## Why the peak was high

Meal rise is the median, over logged meals of at least 15 g, of the highest glucose in the next 125 minutes minus the glucose at the meal.

In the UVA/Padova gut, as coded in simglucose, solid food leaves the stomach at `kmax`, and the liquid compartment empties at a rate that equals `kmax` when the stomach is full or empty and `kmin` while the remaining fraction sits between the patient's `d` and `b`. For `adult#001`, `kmax` is 0.046 per minute (about 22 minutes), `kmin` is 0.0038 per minute, and `b − d` is about half the meal, so that slow phase lasts about two hours. The first fraction, `1 − b` ≈ 0.30, leaves at `kmax` and is absorbed at `kabs` = 0.089 per minute (about 11 minutes). That burst is in plasma before subcutaneous insulin has peaked: the slow insulin rate `ka2` for the same patient is 0.0078 per minute, about 128 minutes, and v2 draws the bolus from about −2 to +28 minutes, so the dose is late as well as, on average, smaller than the carb ratio asks for (`dose_factor` 0.66 to 1.01).

The two-hour window records the burst. The daily mean does not, because the same insulin lowers glucose later. That is why v2 could sit inside the mean-glucose band (138 against a real median of 153) and outside the meal-rise band.

Slowing the three gut rates to 0.55 lowered the two-hour rise and the four-hour rise together. On 32 people the meal-level median fell from the unscaled cohort's 58 mg/dL over two hours and 84 over four hours to 44 and 56, and the peak stayed near 95 minutes, inside the window the metric uses. The metric was not passed by pushing the peak past 125 minutes.

The cost showed up immediately. At `gut_scale` 0.55 and v2 behaviour, coefficient of variation was 23.8 (real floor 30.2) and the median time above 250 was 0 (real floor 1.1). Turning the loop off, weakening it, raising its target, and enlarging meals did not bring the coefficient of variation back: open-loop with the same slow gut and more missed boluses was still 24. The variance was not in the controller.

It is not in the meal peak either, once that peak is the real size. A rise of 45 mg/dL, three times a day, two hours each, contributes on the order of 15 mg/dL to the standard deviation if the rest of the day sits at the mean. The real coefficient of variation is 36 percent at a mean of 153 mg/dL, a standard deviation of about 55. The 2008 model cannot supply the difference. Its endogenous production is

```
EGP = kp1 − kp2 · Gp − kp3 · X
```

with `kp1` constant across the day. A sine of amplitude 0.45 on `kp1`, peaking at 06:00, is the dawn swing the equation does not have. Amplitude 0.25 left the coefficient of variation at 28.1, still outside. Amplitude 0.45 put it at 31.4 on the same 32 people, with meal rise still 46.6. The larger missed-bolus rate is what put time above 250 back (1.6 on that probe) without moving the median meal, because a person who misses well under half their meals still has a bolused meal as the median.

## What is still a different shape

The gate reads medians. Two spreads are still not the real ones.

Meal rise runs from 21 to 79 (10th to 90th percentile) against a real 28 to 63. The centre matches. The tails are wider, mostly from the meals that were missed: those rises are large, and the meals that were fully covered rise less than a real meal.

Boluses per day have a median of 3.3, just inside the real band, and a 90th percentile of 4.8 against a real 62. The real upper tail is automated microboluses. This generator's loop adjusts basal and does not write those small boluses. That was already true in v2 (90th percentile 5.7) and it is not a gate metric.
