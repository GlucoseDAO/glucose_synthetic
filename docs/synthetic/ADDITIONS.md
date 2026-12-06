# Additions beyond the original UVA/Padova model, and the measures behind each

The GPU simulator (`synthetic.gpu`, [GPU_SIMULATOR.md](GPU_SIMULATOR.md)) starts from the UVA/Padova 2008 model as
simglucose implements it and adds mechanisms on top. Anton asked that every addition be justified with measures for
the paper. This file is that ledger: one section per addition, with the mechanism, its sources, the realism gate with
and without it, a statistic aimed at what it changes, and a verdict.

The verdicts use three words: **keep** (on by default), **keep off by default** (the code stays and the setting is
off, because the measures do not yet support switching it on) and **reject** (removed). An addition is switched on
only when, with the behaviour calibrated for it, it is at least as close to the real records as the original model
with the same calibration, both on the realism gate and on its own aimed statistic.

**Where they stand (5 December 2026).**

| Addition | Default | Why |
|---|---|---|
| Rescue gut | on | After recalibration (grid 7) it is closer to MetaboNet than the original on both seeds, and its rebound after a low matches the real one. |
| Insulin types | off | Right per dose, but with the same calibration it is further from MetaboNet than the original, and corrections act more slowly than they already did; scaled insulin action does not change that (section 5). |
| Logging and correction timing (behaviour) | off | More logging closes part of the correction gap but logs more carbohydrate a day than MetaboNet and explains more glucose rises than real records do; holding corrections while glucose rises flattens the rise before a correction without moving the drop per unit (section 6). |
| Meal composition (fat and protein slow emptying) | off; on by the rule with the carbohydrate-proportional reference, pending the counterfactual population | With the Mayo reference scaled to the meal's carbohydrate it is slightly closer to MetaboNet on both seeds; with the reference by body weight it speeds most meals and is further (section 7). |
| Fat's late insulin resistance, protein's late glucose, diet types | off | Each moves the late part of the meal curve towards the real one but costs the gate (fewer lows, more highs, a larger meal rise) without a recalibration (section 7). |
| Scaled insulin action | off | In correction windows with no carbohydrate eaten the simulated drop per unit already matches MetaboNet's, so the bodies need no scaling for it; the logged-only gap comes from unlogged carbohydrate (section 5). |

Sections 1 to 3 are the first measurement, at the calibration then in force (grid 6). Section 4 is the
recalibration and the measurement that sets the defaults above. Section 5 is the insulin-action scaling and what the
correction statistic turned out to measure. Section 6 is behaviour, not physiology: how much people log and when
they correct. Section 7 is meal composition. Section 8 adds a measure the gate lacks: how hard the population is
to forecast for a model trained on real data.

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

At the grid-6 calibration the baseline itself did not pass the gate at this size: the median rise after a logged meal is 63.7 mg/dL against
a real 90th percentile of 63.0. REALISM_v4 passed at 200 people from the CPU generator, so this is a property of
the calibrated GPU population rather than of either addition, and every variant in sections 1 to 3 is read against
the baseline as well as against the band. The grid-7 calibration of section 4 passes it. A noise-free glucose outside 40 to 400 mg/dL flags a person for redrawing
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

**Verdict: keep off by default** (rule at the top of this file, read in section 4). The pharmacokinetics are right
per dose and the code stays, behind `insulin_types`. After the behaviour was recalibrated with it on (section 4) it is
still further from MetaboNet than the original with the same calibration, on two seeds, and corrections stay slower
(half the drop at 120 minutes against 107.5 to 110, and 82.5 in real records on a pump or injections).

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

**Verdict: keep, on by default since the recalibration of section 4** (rule at the top of this file). At the grid-6
calibration it traded a better 60-minute reading for a worse rebound and a larger meal-rise. That rebound came from the
rescue behaviour as much as from the gut: people ate 0.2 to 0.45 g/kg, times up to 1.5. With rescues of 0.15 to
0.35 g/kg, times 0.7 to 1.2, and lows noticed sooner (grid 7), the rescue gut puts the highest reading within two
hours of a low at 141 mg/dL against a real 140, where the original with the same calibration reaches only 118, and
the whole population is closer to MetaboNet than the original on both seeds. The first half hour still lags the real
one by about 10 mg/dL.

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
band and double time below 54. Section 4 repeats this after recalibration: together they are further from MetaboNet
than the original with the same calibration, because of the insulin types.

## 4. Recalibration with the additions on (5 December 2026)

Both additions moved the population away from the real records at the calibration they were measured with (grid 6),
which had been fitted on the original model. So the behaviour was recalibrated with them on, the correction statistic
was first made fair, and the with-and-without comparison was repeated.

**A fair correction statistic.** On a loop the pump changes the basal during the three hours after a correction, so
real loop corrections do not measure the bolus alone. The fair statistic takes every MetaboNet `fit` person on a pump
without automation or on injections (`insulin_delivery_modality` SAP or MDI: 188 people, 135 with three events or
more), and only windows whose basal stays within 0.05 U/h from two hours before to three hours after, with the other
conditions as before. A steady subset also asks that glucose moved less than 0.5 mg/dL a minute over the 30 minutes
before, which excludes corrections given into a rise. The simulator is read the same way on its pump and injection
users. Medians over people:

| Real records | Drop per unit, mg/dL | Minutes to half the drop | Rise before, mg/dL a minute |
|---|---|---|---|
| Pump and injections, constant basal | 38.1 | 82.5 | 0.2 |
| The same, steady glucose before | 36.8 | 82.5 | |
| Loop users | 48.9 | 75 | 0.6 |

The simulated fair figure is half the real one, 13.5 to 22 mg/dL per unit with half the drop at 107.5 to 120 minutes,
across the ten settings of grid 7 and every arm below; no behaviour setting moves it. **The reason is the logging, not
the bodies** (section 5 measures it). In about half the simulated fair windows (49 % on both seeds) the person ate
carbohydrate they did not log, so the window passes the "no carbohydrate logged" test while a meal or a rescue offsets
the correction. In the windows with no carbohydrate eaten at all, the simulated drop is 30 to 38.5 mg/dL per unit, as
in the real records. Real records hide unlogged carbohydrate too, so the like-for-like figure stays the logged-only
one; what the difference shows is that a simulated correction is far more often a response to an unlogged meal than a
real one can be. The speed gap remains in the clean windows (half the drop at 105 minutes against 82.5). The bodies'
own correction factor, measured by titration over four to six hours at raised glucose (`life.titrate`), is a median
28 to 31 mg/dL per unit, against about 21 in the templates' own table.

**The calibration grid** (`GRID7` in `synthetic.gpu.calibrate`, run by `synthetic.gpu.additions --arms grid:GRID7`
with both additions on, 1,000 people over 14 days, seed 20261201). Each setting is scored by the mean absolute log
ratio of the simulated to the real median over ten targets: time in range, below 70 and 54, above 250, the rise after a
meal, the fair drop per unit and minutes to half the drop, the reading 30 and 60 minutes after a low, and the share of
14-day stretches in which the sensor reads 40 or 400 (64 % of real ones). 0.1 is about 10 % off on average.

| Setting | Score | Time in range % | Below 70 % | Rise after a meal | Highest 2 h after a low | Gate |
|---|---|---|---|---|---|---|
| Grid 6 (as before) | 0.370 | 61.4 | 3.62 | 76.3 | 156.3 | not passed |
| Earlier meal boluses | 0.312 | 62.7 | 3.27 | 67.4 | 157.8 | not passed |
| Firmer dosing (bias 1.1 to 1.7) | 0.403 | 61.4 | 4.29 | 76.0 | 157.5 | not passed |
| Earlier boluses, firmer dosing | 0.344 | 63.2 | 3.75 | 68.2 | 159.9 | not passed |
| Smaller rescues | 0.385 | 63.4 | 3.99 | 70.9 | 134.3 | not passed |
| Lows noticed sooner | 0.348 | 61.5 | 3.41 | 76.1 | 164.0 | not passed |
| Earlier boluses, smaller rescues, sooner noticing | 0.276 | 65.3 | 3.17 | 63.9 | 138.7 | not passed |
| The same, firmer dosing | 0.318 | 65.6 | 3.75 | 64.1 | 139.4 | not passed |
| **The same, smaller meals (chosen)** | **0.234** | 66.2 | 2.90 | 60.6 | 138.9 | passed |
| The same, firmer dosing, smaller counting error | 0.283 | 66.1 | 3.57 | 63.6 | 139.7 | not passed |

The chosen setting, now the default in `simulation.yaml`: meals 70 to 100 % of the plan (was 75 to 110 %), meal
boluses planned 20 minutes before to 10 minutes after the meal (was 10 before to 20 after), injection meal shots 30
minutes before to 15 after (was 20 before to 45 after), up to 20 % of meal boluses late (was 35 %), rescues of 0.15 to
0.35 g/kg (was 0.2 to 0.45) times 0.7 to 1.2 (was 0.8 to 1.5), and a low between 55 and 70 noticed with a chance of
30 to 80 % each five minutes (was 15 to 50 %).

**With and without, after recalibration.** The original model with the old calibration, the original with the new
one, each addition with the new one, and both. Seed 20261201; seed 20261205 in brackets.

| Measure | Real | Original, grid 6 | Original, grid 7 | Insulin types, grid 7 | Rescue gut, grid 7 | Both, grid 7 |
|---|---|---|---|---|---|---|
| Score (lower is closer) | | 0.228 (0.242) | 0.204 (0.210) | 0.212 (0.219) | **0.176 (0.171)** | 0.235 (0.220) |
| Realism gate | | not passed (not passed) | passed (passed) | passed (passed) | passed (passed) | passed (passed) |
| Time in range, % | 69.7 | 65.4 (64.9) | 69.4 (69.0) | 66.7 (66.7) | 69.0 (68.6) | 66.2 (66.6) |
| Below 70, % | 2.3 | 2.85 (2.88) | 2.18 (2.23) | 2.80 (3.03) | 2.27 (2.38) | 2.90 (2.98) |
| Below 54, % | 0.4 | 0.45 (0.47) | 0.27 (0.27) | 0.42 (0.45) | 0.32 (0.37) | 0.50 (0.50) |
| Above 250, % | 5.7 | 7.2 (6.9) | 5.1 (4.7) | 6.0 (5.7) | 5.2 (4.9) | 6.1 (5.8) |
| Rise after a meal, mg/dL | 45.0 | 63.7 (64.7) | 49.8 (49.3) | 56.6 (57.1) | 52.9 (52.2) | 60.6 (60.1) |
| Fair correction, drop per unit | 38.1 | 19.5 (17.9) | 19.2 (19.1) | 19.1 (19.3) | 19.7 (20.2) | 17.7 (19.1) |
| Fair correction, minutes to half the drop | 82.5 | 110 (110) | 107.5 (110) | 120 (120) | 107.5 (107.5) | 120 (117.5) |
| Loop correction, drop per unit | 48.9 | 19.1 (17.5) | 17.8 (17.5) | 22.0 (18.4) | 19.1 (16.4) | 21.5 (17.9) |
| After a low: minutes back to 80 | 35 | 50 (50) | 45 (45) | 50 (50) | 47.5 (50) | 50 (50) |
| After a low: glucose 30 min on | 78 | 68.8 (68.5) | 71.7 (71.7) | 70.1 (70.3) | 68.8 (68.5) | 67.9 (68.1) |
| After a low: glucose 60 min on | 105 | 89.6 (89.2) | 88.0 (87.5) | 86.6 (84.5) | 92.7 (91.4) | 91.3 (89.4) |
| After a low: highest within 2 h | 140.2 | 130.0 (131.7) | 118.6 (116.8) | 118.6 (117.0) | 141.3 (140.5) | 138.9 (138.4) |
| 14-day stretches reading 40 or 400 | 0.64 | 0.61 (0.61) | 0.46 (0.47) | 0.56 (0.58) | 0.51 (0.53) | 0.62 (0.65) |
| People outside 40 to 400 (noise-free) | | 462 (455) | 304 (288) | 397 (390) | 336 (338) | 439 (425) |

**Reading.**

- The recalibration helps the original model too: it passes the gate where grid 6 did not, and its score falls from
  0.23 to 0.21. It also thins the tails: the share of fortnights that touch 40 or 400 falls from 0.61 to 0.46,
  against a real 0.64.
- **Rescue gut: on.** With the same calibration it is closer to MetaboNet than the original on both seeds (score 0.17
  against 0.21), passes the gate, and on its aimed statistic it brings the reading an hour after a low closer (92
  against 88, real 105) and the highest within two hours to the real one (141 against 118, real 140). It gives up
  3 mg/dL at 30 minutes (69 against 72, real 78) and adds 3 mg/dL to the rise after a meal, because half the rescues
  are logged and a logged rescue of 15 g or more counts as a meal there.
- **Insulin types: off.** With the same calibration it is further from MetaboNet than the original on both seeds
  (0.21 to 0.22 against 0.20 to 0.21). On its aimed statistic, corrections take 120 minutes to half the drop against
  107.5 to 110, further from the real 82.5, and the drop per unit does not change. Its rise after a meal is 7 mg/dL
  higher and time in range 2.5 points lower. Only the tails move towards the real records. The calibration was
  chosen with both additions on, so a calibration fitted to insulin types alone could close some of that gap; but the
  correction speed, which the calibration cannot move, is the statistic that should improve if the insulin were the
  problem, and it gets worse.

## 5. Scaled insulin action, and what the correction statistic measures (5 December 2026)

**Why it was tried.** After section 4 a logged-only fair correction lowered glucose by 19 mg/dL per unit in three
hours in the simulator against 38 in MetaboNet, with half the drop at 107.5 to 110 minutes against 82.5, and no
behaviour setting moved it. The templates' own correction factors (median 21 mg/dL per unit in simglucose's table)
are low against real people's, so the template physiology looked responsible. simglucose ships the 2008 virtual
population; the Padova and Virginia group rebuilt it for the 2013 version so that the distributions of carb ratio and
correction factor match real people's (Dalla Man et al. 2014, *J Diabetes Sci Technol* 8:26,
https://pmc.ncbi.nlm.nih.gov/articles/PMC4454102/), which supports the reading that the older population is less
insulin-sensitive than real people.

**Mechanism** (`insulin_action: true`, `synthetic.gpu.insulin.apply_action`). Each person's insulin sensitivity is
multiplied by S, a median times a log-normal spread: Vmx (insulin-dependent glucose uptake) and kp3 (insulin's
suppression of the liver's glucose output), with kp1 raised by (S - 1) kp3 Ib so the basal steady state is unchanged
(a test). The speed of insulin action is multiplied by R: p2u (remote insulin action on uptake) and ki (the delay of
its action on the liver). Insulin clearance (m1, m2, m4, m30) is left alone, since it would change plasma insulin and
with it every basal rate. People's meal doses follow their body: they are multiplied by (template correction factor
over the body's) to the power `action_meal_doses`. With 0 the doses stay as they were and a sensitivity of 2 put time
below 70 at 6 to 7.6 %, against a real 2.3. A clean dose experiment on all 30 templates (1 U at basal against an
untouched twin) puts a unit's three-hour drop at 25 mg/dL for the templates, 44 at S = 2 and 62 at S = 2 with R = 4;
half of that drop comes at 96, 92 and 80 minutes.

**The fit** (one seed, 1,000 people over 14 days, R = 2, no spread beyond the templates' own, which is already wider
than the real one):

| S | Meal doses | Score | Gate | Below 70 % | Fair drop per unit | Fair drop, no carbs eaten | Minutes to half |
|---|---|---|---|---|---|---|---|
| 1 (grid 7) | | 0.204 | passed | 2.18 | 19.2 | 38.5 | 107.5 |
| 1.5 | to the power 1 | 0.153 | passed | 1.98 | 29.5 | 51.4 | 100 |
| 1.5 | to the power 0.5 | 0.128 | passed | 2.85 | 27.9 | 43.4 | 100 |
| 2.0 | to the power 1 | 0.118 | passed | 2.26 | 35.4 | 54.7 | 100 |
| 2.0 | to the power 0.5 | 0.193 | passed | 3.84 | 32.9 | 51.6 | 105 |

A first grid of this kind is not reported: with action scaled and neither insulin types nor the rescue gut on, the
simulator still ran the unscaled bodies (fixed, with a test). Speed R from 1 to 2.2 moved the half-drop time by 5
minutes at most in every setting, so the slow fall is not set by p2u and ki.

**What the correction statistic measures (the decisive measure).** The like-for-like statistic counts only logged
carbohydrate on both sides, because real records hide unlogged carbohydrate too. In the simulator, 49 % of the
logged-only fair windows (on both seeds, and in every arm) hold carbohydrate the person ate and did not log. In the
windows with none eaten, the grid-7 simulator lowers glucose by 38.5 and 30.4 mg/dL per unit on the two seeds (82 and
83 people with three windows or more), against the real logged-only 38.1. So a simulated correction is very often a
response to an unlogged meal or rescue, which then offsets it, and the bodies need no scaling for the drop per unit.
Real glucose before a fair correction is flat (rising 0.2 mg/dL a minute); simulated glucose rises 0.3 to 0.4 before
the logged-only windows and 0.7 to 0.8 before the carbohydrate-free ones. That is the second handle: simulated people
correct into glucose still rising from a meal eaten one to three hours before, which real people rarely do. Both point
to the generator's logging and correction timing (`log_prob`, 45 to 100 % of meals logged; half the rescues logged;
corrections at the next check above the threshold, whatever the trend), which grid 7 does not set, rather than to
insulin action. The speed gap is real in the carbohydrate-free windows too (half the drop at 105 minutes against
82.5), and neither the speed scaling nor the insulin types close it.

**With and without, two seeds** (S = 1.5, R = 2, meal doses to the power 0.5; seed 20261201, seed 20261205 in
brackets):

| Measure | Real | Grid 7 | + action | + action + insulin types | + action + rescue gut | All three |
|---|---|---|---|---|---|---|
| Score | | 0.204 (0.210) | 0.128 (0.140) | 0.246 (0.243) | 0.161 (0.171) | 0.293 (0.290) |
| Score without the fair drop per unit | | 0.151 (0.156) | 0.108 (0.119) | 0.228 (0.232) | 0.145 (0.157) | 0.278 (0.286) |
| Realism gate | | passed (passed) | passed (passed) | passed (passed) | passed (passed) | passed (passed) |
| Time in range % | 69.7 | 69.4 (69.0) | 65.8 (66.5) | 63.0 (63.2) | 65.4 (65.6) | 62.2 (62.8) |
| Below 70 % | 2.3 | 2.18 (2.23) | 2.85 (3.03) | 3.55 (3.62) | 3.05 (3.16) | 3.67 (3.82) |
| Below 54 % | 0.4 | 0.27 (0.27) | 0.40 (0.42) | 0.60 (0.62) | 0.57 (0.60) | 0.77 (0.79) |
| Above 250 % | 5.7 | 5.1 (4.7) | 6.1 (6.0) | 7.6 (7.6) | 6.3 (6.2) | 7.7 (7.7) |
| Rise after a meal | 45.0 | 49.8 (49.3) | 44.9 (43.9) | 53.3 (52.9) | 46.7 (47.2) | 56.9 (57.0) |
| Fair drop per unit, logged-only | 38.1 | 19.2 (19.1) | 27.9 (27.4) | 25.2 (27.2) | 28.1 (28.4) | 25.0 (27.5) |
| Fair drop per unit, no carbohydrate eaten | | 38.5 (30.4) | 43.4 (41.3) | 54.8 (44.7) | 42.8 (41.3) | 45.9 (39.5) |
| Fair minutes to half the drop | 82.5 | 107.5 (110) | 100 (102.5) | 115 (115) | 100 (102.5) | 115 (115) |
| Loop drop per unit | 48.9 | 17.8 (17.5) | 24.5 (28.8) | 28.3 (27.0) | 26.2 (28.9) | 30.2 (26.1) |
| Glucose 30 / 60 min after a low | 78 / 105 | 71.7 / 88.0 | 71.1 / 90.0 | 69.5 / 87.9 | 66.9 / 93.2 | 66.1 / 90.8 |
| Highest within 2 h of a low | 140.2 | 118.6 (116.8) | 119.9 (120.2) | 121.4 (119.7) | 147.2 (145.4) | 148.0 (144.5) |
| Fortnights reading 40 or 400 | 0.64 | 0.46 (0.47) | 0.56 (0.58) | 0.68 (0.67) | 0.65 (0.65) | 0.74 (0.75) |
| People outside 40 to 400 | | 304 (288) | 403 (421) | 523 (517) | 446 (460) | 546 (578) |

The real per-person spread of the fair drop per unit (10th to 90th percentile 17.6 to 67.6) is narrower than every
simulated one (about 5 to 77 in grid 7, 9 to 89 with the action scaling), so no extra spread was added.

**Verdicts** (rule at the top of this file: on only if, in windows that truly have no carbohydrate, the scaling is
still needed to match the real 38 without breaking the gate).

- **Scaled insulin action: keep off by default.** Without it the carbohydrate-free drop is already 30 to 38.5 per
  unit against 38; with it 41 to 43, past the real value. It does improve the population on the other targets (score
  without the correction term 0.11 to 0.12 against 0.15 to 0.16: the rise after a meal, time below 54 and the tails
  come to the real values) at the cost of time below 70 (2.9 to 3.0 against 2.3) and time in range (66 against 70).
  That gain is a calibration effect of firmer bodies, not evidence about insulin action, and is recorded here for a
  later behaviour grid. The fitted values stay in `simulation.yaml` behind the switch.
- **Insulin types on top of it: keep off.** With the action scaling they still slow corrections (115 minutes to half
  the drop against 100) and move every gate target away from MetaboNet (score 0.25 against 0.13).
- **Rescue gut on top of it:** it again brings the rebound after a low to the real one (145 to 147 against 140, where
  the scaled bodies alone reach 120) and costs about 4 mg/dL 30 minutes on. It stays on, as section 4 decided on the
  default bodies.
- **Next:** the logging and correction timing. The share of meals and rescues logged, and a correction rule that waits
  for glucose to stop rising, are behaviour settings to fit on the logged-only fair statistic and the rise before it;
  that is where the 19 against 38 gap lives.

## 6. Behaviour: logging and correction timing (6 December 2026)

**Why.** Section 5 found that 49 % of the simulator's logged-only fair correction windows hold carbohydrate the person
ate and did not log, and that simulated people correct into glucose still rising (0.4 mg/dL a minute before a fair
correction, against a real 0.2). Two behaviours could cause that, and each is now a setting in `simulation.yaml`.

**Mechanisms.**

- **Logging.** The share of meals a person logs is the generator's `log_prob` (each person 45 to 100 % in grid 7), and
  the chance a rescue is logged is `rescue_log_share` (0.5 in grid 7). Logging changes the record, never the body, so
  every glucose number stays the same and only the logged carbohydrate, the meal-rise metric and the correction
  statistic move.
- **Holding a correction.** A share of people (`correction_wait_share`) do not correct while glucose has risen more
  than `correction_wait_slope` mg/dL a minute over the last 15 minutes, or within `correction_after_meal_min` minutes
  of eating 10 g or more, unless they are above 300 mg/dL. The person is drawn once, from a random stream of their own.
  Off (share 0) it is grid 7.

**A real bound on logging.** MetaboNet does not say which meals went unlogged, so the rate cannot be read directly.
One handle: of all meal-like rises in the real records (glucose up 40 mg/dL or more within an hour from a local low of
80 or more, two hours apart, in people who log carbohydrate at all; 64,580 rises), 31 % have carbohydrate logged from
45 minutes before to 15 after. The same estimator on the simulator gives 49 % with grid 7's logging. Real rises also
come from things the simulator does not have (dawn, sensor artefacts, unmodelled snacks), so 31 % is a floor on real
logging rather than an estimate of it; but it does not support a simulator that logs more than it already does.

**Grid 8** (`GRID8` in `synthetic.gpu.calibrate`, run by `synthetic.gpu.additions --arms behaviour:GRID8` on grid 7 with
the rescue gut, 1,000 people over 14 days, two seeds). The score is grid 7's ten targets plus the rise before a fair
correction and the share of rises with carbohydrate logged.

| Setting | Score | Gate | Fair drop per unit | Rise before, mg/dL a minute | Unlogged carbs in fair windows | Rises with logged carbs | Logged carbs g a day | Time in range % |
|---|---|---|---|---|---|---|---|---|
| Real | | | 38.1 | 0.2 | | 0.31 | 119 | 69.7 |
| Grid 7 | 0.219 (0.231) | passed (passed) | 19.7 (20.2) | 0.4 (0.5) | 0.49 (0.49) | 0.49 (0.49) | 144 (147) | 69.0 (68.6) |
| Meals logged 70 to 100 % | 0.220 (0.245) | passed (passed) | 25.9 (21.4) | 0.5 (0.6) | 0.34 (0.35) | 0.57 (0.57) | 172 (172) | 69.0 (68.6) |
| Meals logged 85 to 100 % | 0.220 (0.256) | not passed | 31.7 (22.9) | 0.6 (0.7) | 0.22 (0.21) | 0.62 (0.62) | 187 (189) | 69.0 (68.6) |
| Rescues logged 80 % | 0.224 (0.234) | passed (passed) | 19.6 (20.3) | 0.4 (0.5) | 0.48 (0.48) | 0.49 (0.49) | 151 (154) | 69.0 (68.6) |
| Hold corrections (70 % of people, 0.5 mg/dL/min, 120 min after a meal) | 0.203 (0.214) | passed (passed) | 19.8 (20.0) | 0.3 (0.4) | 0.51 (0.51) | 0.49 (0.49) | 144 (147) | 68.2 (68.1) |
| Hold firmly (90 %, 0.3, 150 min) | 0.213 (0.208) | passed (passed) | 18.2 (20.0) | 0.3 (0.4) | 0.55 (0.54) | 0.49 (0.49) | 144 (146) | 67.9 (67.5) |
| Log both more, hold | 0.203 (0.253) | not passed | 34.6 (23.2) | 0.5 (0.7) | 0.22 (0.21) | 0.62 (0.62) | 194 (194) | 68.2 (68.1) |
| Log both more, hold firmly | 0.205 (0.234) | not passed | 34.4 (27.3) | 0.5 (0.7) | 0.24 (0.22) | 0.62 (0.62) | 194 (194) | 67.9 (67.5) |

Seed 20261201, seed 20261205 in brackets. Time below 70 stays at 2.2 to 2.4 % in every setting (real 2.3), and the
recovery from a low does not change (30 minutes on 68.5 to 68.9 mg/dL, real 78; the highest within two hours 140 to
141, real 140).

**Reading.**

- **More logging raises the logged-only drop per unit, as section 5 predicted:** fewer windows hold unlogged
  carbohydrate (22 % instead of 49 %), and the drop rises from 20 to 23 to 35 mg/dL per unit, though it is noisy
  between seeds because fewer people keep three windows. It costs everything else that reads the log: logged
  carbohydrate reaches 172 to 194 g a day against a real 119 (the gate's band ends at 185), and the share of rises with
  carbohydrate logged moves from 49 % to 62 %, further from the real 31 %. The real records do not show a population
  that logs more than the simulated one, so the logging rate is not what makes the simulated corrections weak. What
  differs is when unlogged carbohydrate falls: in the simulator it falls inside correction windows, because a missed
  bolus makes the high that is corrected; in real records, whatever is unlogged evidently falls there less often.
- **Holding corrections works on its own target and nothing else:** the rise before a fair correction falls from 0.4
  to 0.5 to 0.3 to 0.4 mg/dL a minute (real 0.2), the score improves by 0.016 to 0.023 on both seeds, about the
  difference between the two seeds themselves, and the drop per unit does not move (18 to 20). Time in range falls by
  about one point.

**Verdict: keep grid 7; both behaviours stay off by default** (rule of this task: change grid 7 only for a setting
clearly closer on the combined score on both seeds). Holding corrections is closer on both seeds but by about the seed
spread, and it does not touch the drop per unit it was meant to; more logging fails the gate. The settings stay in
`simulation.yaml` at grid 7's values. The logged-only drop per unit (20 against 38) is therefore still open; the next
place to look is the coupling between a missed bolus and an unlogged meal, which the generator draws independently.

## 7. Meal composition: fat, protein and diet (6 December 2026)

**Why.** The gut model is driven by carbohydrate alone. Fat delays the rise, protein adds late glucose, fat lowers
insulin sensitivity hours later, and people eat different diets
([MEAL_COMPOSITION_EVIDENCE.md](MEAL_COMPOSITION_EVIDENCE.md): Smart 2013, Wolpert 2013, Bell 2020, Paterson 2016
and 2019, Normand 2001, Faggionato 2026, Laxminarayan 2015, MI-OMM 2024, T1DEXI, Sweden 2025, FinnDiane 2019,
Fisher 2023). The gut parameters were fitted on the Mayo meal (10 kcal/kg, 45 % carbohydrate, 40 % fat, 15 %
protein), so a composition term must leave that meal unchanged.

**Mechanisms** (`synthetic.gpu.meals`, each a setting of `simulation.yaml`, all off by default):

1. `meal_composition`. Each meal gets fat F and protein P from its carbohydrate and the person's diet: energy is the
   carbohydrate's 4 kcal/g over the diet's carbohydrate share, split by the diet's fat and protein shares (standard
   45, 37 and 18 % of energy). Dinner is richer (fat and protein times 1.25, breakfast 0.8, snacks 0.9), and fat and
   protein vary from meal to meal with a log-normal spread of 0.3, correlated 0.7. kmax and kmin are multiplied by
   exp(−kF (F − F_ref) − kP (P − P_ref)), floored at 0.5, from the meal until the next one. kP is 0.004 per g. The
   reference (`meal_reference`) is the Mayo meal either by body weight (0.44 and 0.37 g/kg, as proposed) or in
   proportion to the meal's carbohydrate (31 g of fat and 26 g of protein per 79 g).
2. `meal_fat_resistance`. Vmx and kp3 are multiplied by (1 − 0.0035 F) from 2 to 10 hours after a meal (Laxminarayan).
3. `meal_protein_glucose`. 0.2 g of glucose per g of protein appears through a gamma kernel that starts 90 minutes
   after the meal and peaks 4.5 hours after it, from 12.5 g of protein with carbohydrate, or 75 g alone (Paterson).
   It enters plasma glucose appearance directly.
4. `diet_types`, `meal_speed_log_sd`, `breakfast_speed`. 7 % of people eat low-carbohydrate (20 % of energy, 45 % of
   the standard carbohydrate) and 0.75 % very low (8 %, 18 %); energy stays, so their meals carry more fat and
   protein, and their meals, logs and meal doses shrink with the carbohydrate. Each meal's gut speed varies
   log-normally (0.2) and breakfast is 1.2 times faster.

The counterfactual population (`synthetic.gpu.population`) does not carry the per-minute meal arrays into its branch
replays yet, and refuses to run with any of these on rather than write branches that would not replay.

**Calibration check of kF** (Faggionato 2026: the share of a meal absorbed by 2 hours falls from 0.51 to 0.40 above
20 g of fat, a ratio of 0.78). A 50 g meal through the ten adult templates' own guts, with 10 g against 35 g of fat and
20 g of protein, medians:

| kF per g | Absorbed by 2 h, 10 g fat | Absorbed by 2 h, 35 g fat | Ratio |
|---|---|---|---|
| 0.01 (proposed) | 0.68 | 0.60 | 0.88 |
| 0.02 (used) | 0.80 | 0.60 | 0.75 |
| 0.03 | 0.90 | 0.59 | 0.65 |

kF = 0.01 gives only half the measured slowing, so the setting is 0.02. The absolute shares are higher than
Faggionato's because the template guts are faster than his fitted ones (MI-OMM's kmax is 0.030 against the templates'
about 0.04).

**Aimed statistics, computed the same way on MetaboNet's fit people and the simulator.** After a logged meal of 20 g
or more with no other carbohydrate logged from an hour before to 5 hours after and no bolus of 0.5 U or more from 30
minutes to 5 hours after it (13,711 real meals of 98 people): the minutes to the peak, and the late rise, mean glucose
4 to 5 hours on minus glucose 2 hours on. Real meals peak at 112.5 minutes (per person; pooled 110) and glucose at 4 to
5 hours is level with 2 hours (−1.2 mg/dL); grid 7's simulated meals peak at 92.5 to 95 and fall 20 mg/dL from 2 to
5 hours. The share of logged days under 130 g of carbohydrate is 41 % in MetaboNet against 47 % simulated, but real
logs miss carbohydrate, so it does not bound the diet types.

**With and without**, on grid 7 with the rescue gut, 1,000 people over 14 days; seed 20261201, seed 20261205 in
brackets:

| Measure | Real | Grid 7 | Composition, body-weight reference | + fat resistance | + protein glucose | + diets and meal speed | All, body-weight reference | Composition, carbohydrate reference | All, carbohydrate reference |
|---|---|---|---|---|---|---|---|---|---|
| Score | | 0.217 (0.226) | 0.237 (0.222) | 0.278 (0.264) | 0.232 (0.224) | 0.231 (0.237) | 0.291 (0.303) | **0.208 (0.205)** | 0.289 (0.307) |
| Gate | | passed (passed) | passed (passed) | passed (passed) | passed (passed) | not passed (passed) | passed (passed) | passed (passed) | passed (passed) |
| Meal peak, minutes | 112.5 | 92.5 (95) | 95 (100) | 95 (97.5) | 95 (100) | 100 (100) | 100 (100) | 95 (95) | 97.5 (97.5) |
| Late rise, mg/dL | −1.2 | −20.6 (−20.3) | −28.7 (−27.4) | −23.8 (−22.5) | −25.2 (−23.7) | −29.0 (−27.2) | −20.6 (−19.3) | −19.3 (−19.0) | −12.7 (−11.8) |
| Rise after a meal (gate) | 45.0 | 52.9 (52.2) | 60.9 (61.2) | 58.5 (58.9) | 59.9 (60.0) | 63.4 (62.5) | 60.5 (59.6) | 51.8 (51.2) | 50.5 (49.6) |
| Time in range % | 69.7 | 69.0 (68.6) | 66.4 (66.8) | 65.6 (65.7) | 66.0 (66.3) | 66.4 (66.9) | 64.2 (64.6) | 68.0 (68.3) | 65.3 (64.8) |
| Below 70 % | 2.3 | 2.3 (2.4) | 2.7 (2.8) | 1.8 (1.9) | 2.2 (2.3) | 2.8 (2.8) | 1.6 (1.5) | 2.2 (2.4) | 1.2 (1.2) |
| Above 250 % | 5.7 | 5.2 (4.9) | 5.8 (5.7) | 6.3 (6.2) | 6.3 (6.1) | 6.1 (5.7) | 7.1 (6.7) | 5.1 (4.9) | 6.3 (6.0) |
| Logged carbohydrate, g a day | 119 | 144 (147) | 148 (151) | 142 (146) | 145 (148) | 143 (145) | 136 (138) | 145 (148) | 135 (137) |
| Logged days under 130 g | 0.41 | 0.47 (0.47) | 0.46 (0.46) | 0.47 (0.47) | 0.47 (0.46) | 0.48 (0.49) | 0.51 (0.51) | 0.47 (0.46) | 0.51 (0.51) |

The columns from "+ fat resistance" to "+ diets" add one piece each to the body-weight composition.

**Reading.**

- **The reference decides the composition term.** The simulator's meals are lighter than the Mayo meal: a 50 g meal
  carries about 18 g of fat, against 0.44 g/kg × 85 kg = 37 g for an average template adult. With the reference by
  body weight almost every meal is therefore leaner than the reference and empties faster, which raises the meal rise
  by 8 mg/dL, lowers time in range by 2.5 points and makes the late fall steeper. Scaled to the meal's carbohydrate,
  the reference leaves a meal of the Mayo composition unchanged at any size, and only the meal-to-meal variation of
  fat and protein and the richer dinners act: the score is closer to MetaboNet on both seeds (0.208 and 0.205 against
  0.217 and 0.226), the gate passes, and the late rise moves slightly towards the real one.
- **The late pieces work on the late curve and cost the gate.** Fat's late resistance and protein's late glucose
  each flatten the late fall (by 3.5 to 5 mg/dL alone, by 6.5 to 7 together with the carbohydrate reference, to −12 against
  a real −1), which is the direction the real records ask for. But raising late glucose without changing any dose
  lowers time below 70 to 1.2 to 1.9 % (real 2.3) and raises time above 250, so the score worsens (0.26 to 0.31). They
  would need a behaviour recalibration (people dosing for rich meals, as Wolpert and Bell measured) before they could
  be judged on the gate.
- **The meal peak stays early** (95 to 100 minutes against 112.5) in every arm: per-meal speed and composition move it
  by at most 7.5 minutes.

**Verdicts** (rule at the top of this file).

- **Fat and protein slowing emptying, carbohydrate-proportional reference: qualifies, kept off by default for now.**
  It is at least as close as grid 7 on the gate and on its aimed statistic on both seeds, but the margin is about the
  seed spread, and the counterfactual population cannot replay it yet. Switch on (`meal_composition: true`,
  `meal_reference: carbs`) once `synthetic.gpu.population` carries the meal arrays.
- **The same with the body-weight reference: reject.** It speeds most simulated meals because they are lighter than
  the Mayo meal, and moves every target away.
- **Fat's late insulin resistance and protein's late glucose: keep off by default.** Right in direction on the late
  curve, wrong on the gate without a matching change in dosing.
- **Diet types and per-meal speed: keep off by default.** They fail the gate on one seed and move no aimed statistic
  towards MetaboNet; the share of low-carbohydrate days cannot be checked against logs that miss carbohydrate.

## 8. Forecastability: what the realism gate does not see (6 December 2026)

**A population can pass the gate better and still be too easy to forecast.** The second counterfactual population,
built with grid 7 and the rescue gut on (20,000 people over 90 days, seed 20261206), sits closer to MetaboNet on the
gate's statistics than the first (grid 6, no rescue gut). Yet a forecaster trained only on real data finds it
easier, not harder: Timestral-28M zero-shot, untouched, on the same held-out templates (600 people, 4,800 origins
each), mean MARD over 30 to 120 minutes:

| Data | Timestral, 72 h context | Timestral, 24 h | Holding the last reading |
|---|---|---|---|
| Real: full corrected iLet | 21.74 | 22.96 | 27.77 |
| Real: MetaboNet validation | 20.96 | 21.71 | 25.58 |
| First population (grid 6) | 18.26 | 19.60 | 24.45 |
| Second population (grid 7 + rescue gut) | 17.18 | 18.38 | 21.85 |

The gap to real iLet grows from 3.5 to 4.6 MARD. The second population is smoother: on 300 people from each, the
coefficient of variation is 0.34 against 0.36, the spread of the one-hour change 37 against 40 mg/dL, and 201 g of
carbohydrate a day against 231. The gate compares distributions (time in range, lows, highs, the rise after a meal);
none of its measures says how much of the next two hours is unpredictable from the past.

**Consequence.** Forecastability by a real-data model is now a measure of every addition, read beside the gate:
Timestral-28M's MARD on the population against real iLet's, nearer being better. It is computed by
`scripts/counterfactual/timestral_zeroshot.py` in the forecasting repository (the run is R.182c there). The likely
sources of real unpredictability that the simulator under-represents are unlogged and mistimed meals, exercise,
sensor artefacts and day-to-day changes in insulin sensitivity; each is a candidate addition, to be judged by this
measure as well as the gate. Serving the simulated people's logged carbohydrate instead of what they ate leaves
the reading where it was (18.35 against 18.26 for the first population, 17.25 against 17.18 for the second; R.182d),
so the carbohydrate channel is not what makes them easy to forecast.

**Zero-shot with and without.** The streamed JEPA trio of the forecasting repository, trained on the second
population instead of the first, forecasts real people worse: mean MARD over 30 to 120 minutes 25.12 against 24.56 on
full corrected iLet, and level on MetaboNet's validation people (24.44 against 24.42); the run is R.182a there,
against R.172b. So grid 7 and the rescue gut, taken together, pass the gate and cost zero-shot. Until an addition that
raises forecastability is in, models train on the first realistic population.

## 9. Carbs logged through the bolus calculator

**What it is.** Real people enter most of their carbohydrate in the pump's or the app's bolus calculator, so the
entry sits at the bolus. The generator logs each meal at the minute it is eaten, with a per-person chance and a
miscount, and decides the bolus apart from the log. With `wizard_logging: true` (`synthetic.gpu.life.wizard_logs`), a
meal whose bolus was given is entered with that bolus, at the minute it was given and with the person's own count, at
the mode's `wizard_share`; any other meal keeps the generator's coin, but only the mode's `alone_log_share` of those
logs is kept, and the mode's `late_log_share` of them are entered 15 to 90 minutes late. A missed bolus therefore also
loses the calculator's entry, so unlogged meals go with missed boluses. The draws come from a stream of their own:
the meals, boluses, bodies and glucose do not move, only the logged channel.

**Source.** MetaboNet's own records, read by `scripts/counterfactual/logging_pattern.py` in the forecasting
repository (R.185 there) and by `logging_summary` here on the realism command's fit people. Of 1,102 people who log
carbs, 56 per cent of carb entries sit at the bolus's own five-minute step (a pump without a loop 91, with a loop 51,
injections 38), 23 per cent have no bolus of 1 U or more within an hour, and 8 per cent are entered 15 minutes or
more after the bolus. The first realistic population puts 6 per cent at the bolus and leaves 46 per cent alone.

**Realism with and without** (1,000 people over 14 days, two seeds, today's defaults otherwise; R.187 and R.187b):

| Measure | Real | Grid 7 | Calculator, round 1 | Calculator, kept |
|---|---|---|---|---|
| Carb entries at the bolus step | 0.56 | 0.07 | 0.40 | 0.56 |
| Carb entries with no bolus within 1 h | 0.22 | 0.44 | 0.40 | 0.34 |
| Boluses with carbs within 1 h | 0.74 | 0.64 | 0.77 | 0.72 |
| meal_rise (gate), mg/dL | 45.0 | 52.9 | 47.5 | 44.3 |
| Drop per unit of a correction with no logged carbs, mg/dL | 38.1 | 19.7 | 24 to 36 | 24 to 28 |
| Gate passes | | both seeds | both seeds | both seeds |

The kept shares are loop 0.8, pump 1.0, injections 0.6 through the calculator, and loop 0.3, pump 0.1, injections 0.5
of the other logs kept (`simulation.yaml`). Two gains came without being fitted: the meal rise reaches the real value,
because fewer meals are logged at the meal and more at a bolus given before it; and corrections with no logged carbs
drop further per unit, because part of what looked like a correction was a meal eaten with a bolus and logged apart
from it. The correction statistic moves by up to 5 mg/dL between two runs of one arm, so its rows are a range.
Carb entries alone on a pump stay too common (0.29 against 0.09); logged rescues are the likely rest.

**Forecastability with and without.** Unchanged. The second population rebuilt with calculator logging (20,000
people, the same seed, identical to the original in every array but the logged carbs) reads 17.28 MARD under
Timestral-28M zero-shot at 72 h of context, against 17.25 without it, with real iLet at 21.74 (R.182e in the
forecasting repository). The addition changes only when carbs are entered, not the glucose, so it neither helps nor
hurts this measure.

**Zero-shot with and without.** Owed: the streamed forecaster reading logged carbs, trained on the second population
as it is and on the same people with calculator logging, both scored on real people (R.188a and R.188b in the
forecasting repository). Until then the switch stays off.

## Supplement: the second seed of the first measurement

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

The full outputs, with every gate row and every aimed statistic, are beside this file:
`ADDITIONS_s20261201.json` and `ADDITIONS_s20261205.json` (sections 1 to 3; written before the fair correction
statistic existed), `ADDITIONS_GRID7_s20261201.json` (the grid) and `ADDITIONS_RECALIBRATED_s20261201.json` and
`ADDITIONS_RECALIBRATED_s20261205.json` (section 4), and `ADDITIONS_ACTION_GRID_s20261201.json` and
`ADDITIONS_ACTION_s20261201.json` / `ADDITIONS_ACTION_s20261205.json` (section 5), and
`ADDITIONS_GRID8_s20261201.json` / `ADDITIONS_GRID8_s20261205.json` (section 6), and
`ADDITIONS_MEALS_s20261201.json` / `ADDITIONS_MEALS_s20261205.json` (section 7). They were written by:

```bash
uv run python -m synthetic.gpu.additions --arms variants --units --people 1000 --days 14 --seed 20261201 \
  --train <MetaboNet train.parquet> --manifest <manifest_v1.json> --out <folder>
uv run python -m synthetic.gpu.additions --arms grid:GRID7 ...
uv run python -m synthetic.gpu.additions --arms final:GRID7:prebolus_rescue_notice_meals ...
uv run python -m synthetic.gpu.additions --arms action:1.5,2.0:2.0:0.0:1.0 ...      # and :0.5
uv run python -m synthetic.gpu.additions --arms action_final:1.5:0.0:2.0:0.5 ...
uv run python -m synthetic.gpu.additions --arms behaviour:GRID8 ...
uv run python -m synthetic.gpu.additions --arms meals ...            # and --arms meals_carbref
```

Grid and final arms are built on grid 6 (`GRID6_SETTING` in `synthetic.gpu.calibrate`) and name both additions, so
they reproduce these runs whatever the defaults are.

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
