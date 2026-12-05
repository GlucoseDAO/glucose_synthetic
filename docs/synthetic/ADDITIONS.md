# Additions beyond the original UVA/Padova model, and the measures behind each

The GPU simulator (`synthetic.gpu`, [GPU_SIMULATOR.md](GPU_SIMULATOR.md)) starts from the UVA/Padova 2008 model as
simglucose implements it and adds mechanisms on top. Anton asked that every addition be justified with measures for
the paper. This file is that ledger: one section per addition, with the mechanism, its sources, the realism gate with
and without it, a statistic aimed at what it changes, and a verdict.

The verdicts use three words: **keep** (on by default), **keep off by default** (the code stays and the setting is
off, because the measures do not yet support switching it on) and **reject** (removed).

## How the measures are taken

`synthetic.gpu.additions` runs one population under each variant of the settings: the same people, meals, sensor
noise and behaviour draws, with only the addition switched. Each addition draws from a random stream of its own, so
switching it changes no other draw. The population is 1,000 people over 14 days, seed 20261201, on one RTX 2080 Ti
(about three minutes a variant), and a second seed, 20261205, repeats it.

- **The realism gate** is the one `synthetic realism` applies (`synthetic.realism`, the same one that wrote
  [REALISM_v4.md](REALISM_v4.md)). The real reference is the 149 MetaboNet people of the manifest's `fit` role that
  the realism command draws by default (150 asked, seed 42), read through the same adapter. The simulated record
  is what a real record shows: the sensor reading, the insulin delivered split into boluses and basal, and the
  carbohydrate the person logged. The gate passes when the simulated median lies inside the real 10th to 90th
  percentile band for every metric marked (gate).
- **The aimed statistics** are computed by one function on the real and the simulated records alike. Each real
  person's series is first laid on a full five-minute grid, so a gap in the sensor never shortens a measured time.
  Each is reported as the median over people of each person's median (people with three events or more), with the
  pooled 25th, 50th and 75th percentiles of all events in brackets.
- **Unit checks** run single doses through the full model on all 30 template bodies (`units()` in the same script)
  and through the evidence fit's one-compartment plasma in `tests/test_gpu_additions.py`.

The baseline itself does not pass the gate at this size: the median rise after a logged meal is 63.7 mg/dL against
a real 90th percentile of 63.0. REALISM_v4 passed at 200 people from the CPU generator, so this is a property of
the calibrated GPU population rather than of either addition, and every variant below is read against the baseline
as well as against the band. A noise-free glucose outside 40 to 400 mg/dL flags a person for redrawing
(`out_of_bounds`); 462 of the 1,000 baseline people touch that bound at least once in 14 days.

## 1. Insulin types and an absorption delay

**Mechanism.** The original model gives every person one subcutaneous insulin, their template's kd, ka1 and ka2,
with no delay before the first subcutaneous compartment, so plasma insulin starts rising at minute 0. With this
addition (`insulin_types: true` in `simulation.yaml`, module `synthetic.gpu.insulin`):

- Each person gets one of four rapid-acting insulins: standard (lispro, aspart; glulisine counted with them), Fiasp,
  ultra-rapid lispro or regular human insulin.
- Their kd and ka2 are multiplied by the type's ratio to the standard row, so each person keeps the spread of their
  template. Their ka1 and their delay τ are set by type.
- By pump, Fiasp and ultra-rapid lispro use rows of their own, fitted by `scripts/evidence/insulin_pump_fit.py`.
  Fiasp's pump row is fitted to its pump-measured ratios against aspart (half of peak 0.64 times, peak 0.69 times,
  exposure in the first 30 minutes 2.95 times) and to its injection tail. Ultra-rapid lispro's pump row is fitted to
  half of its injection effect. A linear model cannot meet all of Fiasp's pump targets at once: the fit reaches half
  of peak at 0.54 times standard, the peak at 0.64 times and 30-minute exposure at 2.5 times.
- The type and τ are written into every population file (`insulin_type`, `insulin_tau`).

| Type | kd | ka1 | ka2 | τ (min) | Route |
|---|---|---|---|---|---|
| Standard | 0.0217 | 0.00001 | 0.0193 | 4.5 | injection and pump |
| Fiasp | 0.0133 | 0.00257 | 0.0311 | 3.6 | injection |
| Fiasp | 0.0125 | 0.00098 | 0.0656 | 0 | pump |
| Ultra-rapid lispro | 0.0772 | 0.00092 | 0.0156 | 0 | injection |
| Ultra-rapid lispro | 0.0314 | 0.00065 | 0.0171 | 1.9 | pump |
| Regular human | 0.0145 | 0.00012 | 0.0147 | 9.4 | injection and pump |

**How τ is implemented.** τ is a buffer of the last minutes' insulin input, not a chain of compartments. The GPU
integrator steps one minute at a time with inputs held constant within the minute, so a buffer delays the input
exactly by whole minutes; a fractional τ is the linear blend of the two neighbouring minutes, which conserves every
unit. A delay chain would add states with rates of n/τ per minute (fast for a short τ, and undefined at τ = 0 for
ultra-rapid lispro) and would replace the evidence fit's pure delay by a gamma-shaped one, so the fitted rows would
no longer mean what they were fitted to. The buffer is part of the state a branch of the counterfactual population
saves and restores, and the unchanged branch still replays the factual run to within 1e-6 mg/dL (a test).

**Who gets which.** The shares come from the bolus insulin MetaboNet records per person
(`insulin_type_bolus` against `insulin_delivery_modality` in `train.parquet`), counted on 2026-12-05:

| Delivery | Recorded | Setting |
|---|---|---|
| Closed loop | about 15 % Fiasp (IOBP2 104, Loop 77), 1.4 % glulisine, no ultra-rapid lispro | Fiasp 15 %, standard otherwise |
| Open-loop pump | about 4 % regular (Novolin R), no Fiasp | regular 4 %, standard otherwise |
| Injections | 11 of 35 people regular, all from one Chinese cohort (ShanghaiT1DM) | regular 7.5 %, standard otherwise |

The trials behind MetaboNet ran around 2017 to 2022, before ultra-rapid lispro. A modern population would differ:
English community dispensing in July 2026 gave ultra-rapid insulin about 18 % of rapid-acting insulin (Fiasp 14.4 %,
Lyumjev 3.9 %; see the evidence file). The ultra-rapid lispro share is a setting at 0 % for now.

**Sources.** [INSULIN_AND_RESCUE_EVIDENCE.md](INSULIN_AND_RESCUE_EVIDENCE.md) sections 1, 2 and 4, and the fits
`scripts/evidence/insulin_type_fit.py` and `scripts/evidence/insulin_pump_fit.py` (our own fits to a mean subject,
not peer-reviewed).

**Unit checks.** In the evidence fit's plasma model, a body with the standard row's kd and ka2 reproduces the
table's onset, half of peak and peak for every type to within 1 minute (the test allows 3). In the full model on the
30 template bodies, medians over bodies, minutes:

| Insulin | Onset | Half of peak | Peak | Half absorbed | 90 % absorbed |
|---|---|---|---|---|---|
| Original model (template insulin) | 1 | 8 | 48 | 82 | 207 |
| Standard | 7.5 | 25 | 71.5 | 107.5 | 243.5 |
| Fiasp, injection | 4 | 13 | 54 | 92 | 232.5 |
| Fiasp, pump | 1 | 12 | 42 | 86.5 | 242 |
| Ultra-rapid lispro, injection | 2 | 11.5 | 38 | 69.5 | 186.5 |
| Ultra-rapid lispro, pump | 4 | 18 | 58.5 | 91.5 | 216 |
| Regular human | 12 | 34 | 99.5 | 152 | 341 |

Measured lispro and aspart reach half of peak at 26.7 to 29 minutes and peak at 40 to 90 (73 minutes at 8 U for
lispro). The standard type matches that, and the original model's 8 minutes to half of peak does not.

**Realism gate**, seed 20261201, simulated medians (out: outside the real band):

| Metric | Real p10 / median / p90 | Original | Insulin types |
|---|---|---|---|
| carbs_per_day (gate) | 36.6 / 119.2 / 184.9 | 162.6 | 168.3 |
| cv (gate) | 30.2 / 35.7 / 43.0 | 35.3 | 37.7 |
| meal_rise (gate) | 28.0 / 45.0 / 63.0 | 63.7 (out) | 69.3 (out) |
| mean_abs_step (gate) | 2.9 / 4.1 / 5.4 | 3.7 | 3.8 |
| mean_glucose (gate) | 123.2 / 152.6 / 176.6 | 158.1 | 161.4 |
| tar_250 (gate) | 1.1 / 5.7 / 15.6 | 7.2 | 8.6 |
| tbr_70 (gate) | 0.7 / 2.3 / 6.4 | 2.9 | 3.5 |
| tdd (gate) | 15.9 / 37.1 / 77.3 | 46.4 | 46.7 |
| tir_70_180 (gate) | 56.9 / 69.7 / 84.8 | 65.4 | 62.2 |
| tar_180 | 10.0 / 27.1 / 40.8 | 31.0 | 33.5 |
| tbr_54 | 0.1 / 0.4 / 1.6 | 0.4 | 0.7 |
| basal_share | 32.4 / 53.5 / 75.9 | 49.8 | 49.4 |
| boluses_per_day | 3.2 / 7.8 / 62.0 | 3.7 | 3.9 |
| autocorr_1h | 0.6 / 0.7 / 0.8 | 0.7 | 0.7 |
| People outside 40 to 400 mg/dL | | 462 | 587 |

**Aimed statistic: how fast an isolated correction bolus acts.** After a bolus of 1 U or more, starting at 150 mg/dL
or more, with no carbohydrate logged from one hour before to three hours after and no other bolus of 0.5 U or more
from two hours before to three hours after: the minutes to half the drop and to the nadir within three hours, and the
drop per unit. Records that log no carbohydrate at all are left out, since they cannot show which boluses had none.

| Statistic | Real | Original | Insulin types |
|---|---|---|---|
| Minutes to half the drop | 77.5 (55 / 80 / 105) | 110 (90 / 110 / 125) | 117.5 (100 / 120 / 135) |
| Minutes to the nadir (3 h cap) | 170 (125 / 170 / 180) | 180 (170 / 180 / 180) | 180 (170 / 180 / 180) |
| Drop per unit, mg/dL | 46.3 (18.1 / 32.7 / 56.8) | 19.1 (9.2 / 19.3 / 42.9) | 18.5 (8.5 / 19.1 / 43.3) |
| Events / people with three or more | 3,936 / 94 | 4,046 / 653 | 3,411 / 592 |

**Reading.** The addition makes each dose's plasma curve match the clamp measurements, which the original does not.
At the population level every number moves away from the real records: corrections act more slowly (half the drop at
117.5 minutes against 110, and 77.5 in real records), the rise after a meal grows by 5.6 mg/dL, time in range falls by
3 points and more people leave 40 to 400. The simulated corrections were already slower and weaker per unit than the
real ones before the change, so the mismatch on that statistic does not come from the insulin's absorption, and a
slower insulin widens it. The likely reason is that the behaviour (dose bias, meal sizes, misses, the loop's ceiling)
was calibrated on the template insulin (`synthetic.gpu.calibrate`, grid 6): a person tuned to a fast insulin is
under-dosed for a slower one. The real correction statistic is also not clean: on a loop the pump changes the basal
during the three hours, and a carbohydrate not logged passes as none.

**Verdict: keep off by default.** The pharmacokinetics are right per dose and the code stays, behind
`insulin_types`. It should be switched on only after the behaviour is recalibrated with it on, and the recalibrated
population is measured here again.

## 2. A fast gut for rescue carbohydrates

**Mechanism.** In the original model the carbohydrate eaten for a low goes through the same gut as a mixed meal, and
the Dalla Man gut's emptying thresholds scale with the dose, so 15 g takes the same course as 75 g. With this addition
(`rescue_gut: true`), rescue carbohydrate goes through three more states with the glucose-drink parameters of Dalla
Man, Camilleri and Cobelli 2006 (kabs 0.205, kmax 0.045, kmin 0.013 per minute, f 0.9) and emptying thresholds fixed
in grams from that fit's 75 g dose (b·D = 64 g, c·D = 19 g), so a rescue dose empties at the fast rate. Meals keep each
person's own gut. The rescue is taken within one minute; what the person eats, logs and the population files record
is unchanged, with the rescue grams also written apart (`rescue`).

**Sources.** [INSULIN_AND_RESCUE_EVIDENCE.md](INSULIN_AND_RESCUE_EVIDENCE.md) section 3 (Dalla Man 2006; Brener 1983
for the constant emptying of glucose; Wiethop and Cryer 1993 for 10 and 20 g peaking at 30 and 45 minutes), and
`scripts/evidence/rescue_gut_shapes.py` and `rescue_gut_zero_order.py`.

**Unit checks.** 15 g through the rescue gut is half absorbed at 44 minutes (test: 42 ± 3 with the dose at one
instant, as in the evidence table). Through the 30 template bodies' own meal guts the same 15 g is half absorbed at a
median 89.5 minutes (10th to 90th percentile 60 to 137), and through the published mixed-meal parameters at 71.

**Realism gate**, seed 20261201: every gate metric moves by 1 mg/dL or 1 point or less, except the rise after a
logged meal, which grows from 63.7 to 68.6 mg/dL. That metric counts any logged carbohydrate of 15 g or more as a meal,
and half the rescues are logged, so a faster rescue raises it without any meal changing. Time below 54 goes from
0.4 to 0.5 %, and people outside 40 to 400 from 462 to 509.

**Aimed statistic: recovery from a low.** From the first reading below 70 mg/dL after 30 minutes at or above 70: the
minutes until the reading is back at 70 and at 80 (censored at 180), the reading 30 and 60 minutes on, and the highest
within two hours.

| Statistic | Real | Original | Rescue gut |
|---|---|---|---|
| Minutes back to 70 | 25 (15 / 25 / 45) | 32.5 (20 / 35 / 50) | 35 (20 / 35 / 55) |
| Minutes back to 80 | 35 (25 / 40 / 65) | 50 (30 / 50 / 70) | 50 (35 / 50 / 65) |
| Glucose 30 min on | 78 (62 / 73 / 90) | 68.8 (57.7 / 68.3 / 79.6) | 66.7 (55.1 / 65.7 / 76.2) |
| Glucose 60 min on | 105 (74 / 94 / 122) | 89.6 (71.8 / 88.6 / 109.4) | 94.8 (74.1 / 94.0 / 119.0) |
| Highest within 2 h | 140.2 (100 / 127 / 163) | 130.0 (102.5 / 129.4 / 170.3) | 158.1 (120.4 / 158.6 / 206.4) |
| Events / people with three or more | 45,216 / 146 | 15,523 / 936 | 16,238 / 937 |
| Rescue carbohydrate, g a day | | 43.7 | 50.7 |

**Reading.** The fast gut brings the reading an hour on to the real one (94.8 against 105 per person, 94 against 94
pooled), but the rebound within two hours overshoots the real one by about 18 mg/dL per person and 32 pooled, where
the original was within 10. The first half hour does not get faster: simulated people are still back at 70 and 80
about 8 to 15 minutes later than real ones, and the reading 30 minutes on stays near 67 against a real 78. That lag is
set by when the simulated person notices and treats a low and by the sensor, not by the gut, so a faster gut cannot
close it. With the fast gut people also eat 6 to 7 g more rescue carbohydrate a day; why is not established (a likely reason
is that the reading still shows the low at the 15-minute recheck, so a second rescue is taken).

**Verdict: keep off by default.** The gut itself matches the measured dose-dependence of gastric emptying, but on
MetaboNet it trades a better 60-minute reading for a worse rebound and a larger meal-rise, and it does not touch the
slow first half hour. It should be revisited together with the behaviour of treating a low (how soon a person
notices, how much they eat, when they recheck), which the slow first half hour points to.

## 3. Both together

Seed 20261201, simulated medians:

| Measure | Real | Original | Both |
|---|---|---|---|
| meal_rise (gate), mg/dL | 45.0 (p90 63.0) | 63.7 (out) | 76.3 (out) |
| tir_70_180 (gate), % | 69.7 | 65.4 | 61.4 |
| tar_250 (gate), % | 5.7 | 7.2 | 8.9 |
| tbr_70 (gate), % | 2.3 | 2.9 | 3.6 |
| tbr_54, % | 0.4 | 0.4 | 0.8 |
| Minutes to half a correction's drop | 77.5 | 110 | 117.5 |
| Minutes back to 80 after a low | 35 | 50 | 50 |
| Highest within 2 h of a low | 140.2 | 130.0 | 156.3 |
| People outside 40 to 400 mg/dL | | 462 | 614 |

The two effects add up and do not cancel: together they push the rise after a meal 12.6 mg/dL further out of the
band and double time below 54. **Verdict: keep both off by default**, as above.

## Supplement: the second seed

Seed 20261205 draws a different 1,000 people and repeats every direction above. Original, insulin types, rescue
gut and both, simulated medians:

| Measure | Real | Original | Insulin types | Rescue gut | Both |
|---|---|---|---|---|---|
| meal_rise (gate), mg/dL | 45.0 | 64.7 | 72.5 | 69.2 | 76.2 |
| tir_70_180 (gate), % | 69.7 | 64.9 | 62.1 | 64.1 | 61.2 |
| tar_250 (gate), % | 5.7 | 6.8 | 8.4 | 7.5 | 8.9 |
| tbr_70 (gate), % | 2.3 | 2.9 | 3.7 | 3.2 | 3.8 |
| Minutes to half a correction's drop | 77.5 | 110 | 120 | 107.5 | 117.5 |
| Glucose 60 min after a low | 105 | 89.2 | 87.0 | 93.8 | 92.4 |
| Highest within 2 h of a low | 140.2 | 131.7 | 131.7 | 160.7 | 157.1 |
| People outside 40 to 400 mg/dL | | 455 | 575 | 508 | 638 |

Between the two seeds the original's medians differ by at most 2 mg/dL or 0.5 points on these rows, well under the
changes each addition makes.

The full outputs, with every gate row and every aimed statistic, are `ADDITIONS_s20261201.json` and
`ADDITIONS_s20261205.json` beside this file, written by:

```bash
uv run python -m synthetic.gpu.additions --people 1000 --days 14 --seed 20261201 \
  --train <MetaboNet train.parquet> --manifest <manifest_v1.json> --out <folder>
```

## Earlier additions, to be measured

Each of these is in the simulator now and has not yet been measured on and off in this way.

### Imperfect behaviour

To be measured. People check their sensor a few times a day, correct when they look, stack insulin, bolus late or
miss boluses, sleep, and treat lows with 0.2 to 0.45 g/kg of carbohydrate (`synthetic.gpu.life`, `Life`).

### Closed loop

To be measured. A share of people (35 %) are on a loop that sets the basal every five minutes from the reading and
its trend, suspends below 75 mg/dL predicted, caps at 1.5 times basal, gives small automatic boluses, and is off
during sensor warm-up and other breaks (`generator_behaviour.Batch`, `life.LifeBatch`).

### Infusion-site failures

To be measured. On a pump or a loop a site fails 0.01 to 0.06 times a day and delivers 20 to 60 % of its insulin for
4 to 24 hours, until the person changes it (`plan_life`, `site_fail_*`).

### Illness

To be measured. About three episodes a year of 5 to 9 days, raising the liver's glucose output and lowering
insulin-driven uptake, raising the loop's target and the chance of a missed bolus (`uva_padova.build_stay`,
`illness_*`).

### Meal-logging errors

To be measured. People miscount carbohydrate by 20 to 60 % (log scale) and log only some meals (`log_prob`), so the
logged carbohydrate differs from what was eaten (`uva_padova.meal_plan`, `generator_behaviour.plan`).
