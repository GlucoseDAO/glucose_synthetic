# How far apart two synthetic users need to be, and how long one user stays useful

Measured on the UVA/Padova v4 generator (`generator_config_v4.json`) so a
pretraining corpus can spend its days on users a forecaster can actually tell
apart. These findings are backend-specific. The numbers are in `VARIABILITY.json`;
the experiment modules are `synthetic.uva_padova.variability_bounds`
and `synthetic.uva_padova.variability_shape`.

The unit is one day of 288 five-minute steps, the history length the past-only forecaster reads. Summaries of that day are mean, spread, extremes, time below 70 and above 180 and 250, step size, one-hour autocorrelation, carbohydrate grams, bolus units, basal units, and the counts of boluses and meals. The first day is dropped: the patient starts at the fasting steady state.

**Short answer.** Fourteen days is enough for one user. By then the cloud of days matches a held-out piece of a 48-day stay, the daily mean glucose has no autocorrelation, and no two days are the same trace (closest pair still 13 to 21 mg/dL apart). Past that, another day redraws the same distribution. A new user is worth generating when the move is at least as large as a fresh meal sequence of the old user. On this generator that is a different published patient, loop versus injections, a loop target about 10 mg/dL away (20 mg/dL to be clear of the noise), a basal factor about 0.10 away (0.20 to be clear), or a missed-bolus rate about 0.10 away. The physiological jitter v4 actually uses, σ = 0.097, does not clear that bar. A cohort built by jittering the 30 published patients has on the order of 100 to 200 distinct users in it, and low hundreds if meal size and dose are counted as their own axis.

## What the ratio means

Every knob was moved on one user: published `adult#001`, the loop on, behaviour at the middle of each v4 range, meals fixed by seed 11, twelve simulated days. The null is the same user with a different meal seed, three seeds, eleven days after the warmup. Its root-mean-square Cohen's d, in units of that user's own day-to-day standard deviation, is 0.32.

The ratio in the table is the perturbed user's shift divided by that null. A knob that does nothing lands at about 0.4 to 0.5, which is the wobble of an eleven-day mean. A ratio near 1.0 is the smallest move that matches a new meal sequence, so it is the minimum worth calling a new user. A ratio near 1.5 or more is a shift that extra days of the original user do not produce. With eleven days these thresholds are rough, good to about a factor of two.

The same comparison on the glucose trace itself, meals held fixed, is a median per-day RMSE and correlation. A second meal seed of the same user sits 37 mg/dL RMSE away, correlation 0.65. That is the path a longer stay already contains.

## Minimum change that makes a new user

| change | ratio | what moves | same-meal glucose |
|---|---|---|---|
| loop turned off | 9.5 | time above 250, +7.5 day-SD; mean glucose +4.2 | |
| `adult#001` to `adult#002`, same behaviour and meals | 2.7 | standard deviation and time above 180, about −1.5 day-SD | |
| loop target +20 mg/dL | 2.5 | mean glucose +2.2 day-SD | |
| loop target +10 mg/dL | 1.1 | mean glucose +1.0 day-SD | RMSE 10 mg/dL, correlation 0.996 |
| loop target +5 mg/dL | 0.65 | inside the meal-seed noise | |
| basal factor +0.20 (midpoint is 0.86) | 1.6 | mean glucose −1.0 day-SD | |
| basal factor +0.10 | 1.0 | the edge | RMSE 7 mg/dL, correlation 0.995 |
| basal factor +0.05 | 0.59 | inside the noise | |
| missed-bolus probability +0.20 (midpoint is 0.33) | 1.4 | basal +1.0 day-SD | |
| missed-bolus probability +0.10 | 0.95 | the edge | |
| meal-size scale +0.20 (midpoint is 1.09) | 1.3 | autocorrelation and bolus totals | |
| meal-size scale +0.10 | 0.74 | inside the noise | |
| dose factor +0.20 (midpoint is 0.84) | 0.94 | bolus totals, 0.8 day-SD | |
| gastric emptying `kmax` and `kmin` together, ×1.40 | 1.2 | one-hour autocorrelation, 1.1 day-SD | RMSE 16 mg/dL, correlation 0.91 |
| the same, ×1.20 | 0.91 | the edge on the trace | RMSE 10 mg/dL, correlation 0.95 |
| insulin sensitivity `Vmx` ×1.40 | 1.1 | basal, 0.8 day-SD | RMSE 9 mg/dL, correlation 0.97 |
| `Vmx` ×1.20 | 0.69 | inside the noise | RMSE 7 mg/dL, correlation 0.99 |

On a 48-day stay the same contrasts are cleaner, because the meal-seed noise shrinks. Energy distance between two meal seeds of `adult#001` is 0.16. The same behaviour on `adult#002` is 1.60. An adolescent with the same behaviour is 1.86, a child is 5.73, and turning the loop off is 4.21.

## Changes that do not buy a new user

These stayed at the meal-seed floor. The trace column is the same-meal RMSE against the 37 mg/dL of a new meal seed.

| change | ratio | same-meal glucose |
|---|---|---|
| v4 jitter, σ = 0.10, three draws, median | 0.40 | |
| the same package at σ = 0.25 | 0.97 | ties the noise, does not clear it |
| intestinal absorption `kabs` ×1.40 | 0.43 | RMSE 3 mg/dL, correlation 0.997 |
| subcutaneous glucose lag `ksc` ×1.50 | 0.48 | RMSE 2 mg/dL, correlation 0.998 |
| insulin-action rate `p2u` ×1.50 | 0.57 | RMSE 3 mg/dL, correlation 0.996 |
| insulin disappearance `ki` ×1.50 | 0.37 | RMSE 7 mg/dL, correlation 0.989 |
| bolus 40 minutes later | 0.58 | RMSE 6 mg/dL, correlation 0.987 |
| carbohydrate-count error +0.20 | 0.50 | |
| fraction of meals written down +0.20 | 0.87 | the carbohydrate channel, +0.7 day-SD; glucose barely moves |
| correction threshold +20, +40 and +80 mg/dL | identical series | this loop user never reached a correction those thresholds would change |

Snack probability is the noisy one. Its mean shift stayed under 1.0 and was not monotone (+0.05, +0.10, +0.20 gave ratios 0.78, 0.97, 0.77), while a nearest-day score jumped around. It is not counted as a separator.

`kmax` and `kmin` are the only body rates that show up on the trace before the move is huge, and only together, which is how the generator already scales them. A 40% move is half a new meal sequence on the raw glucose (16 against 37 mg/dL) and still only at the edge on the day summaries. Absorption, sensor lag and the two insulin time constants at 40 to 50% leave a trace a new meal sequence swamps several times over.

## How long one user is worth

Four stays of 49 days (`adult#001` on a loop, the same person on injections, `adult#002` on a loop, and `adult#001` again with a second meal seed) and two stays of 21 days (one adolescent, one child).

**Literal copies do not appear.** Across 1,128 pairs of days in the 48 days kept from the loop user, none had glucose RMSE under 10 mg/dL. The closest pair was 19 mg/dL. The other adult's closest pair was 13, the injection user's was 17, the child's was 50. The most similar injection-user pair correlated at 0.97, and the 90th percentile of those pairs was 0.90, so a model that normalizes each window will see some near-duplicate shapes. They are the close tail of one distribution, and they are already present in the first two weeks. The series does not start repeating at a later day.

**Days are separate draws around a fixed daily shape.** Lag-1, lag-2 and lag-7 autocorrelation of the daily mean glucose are about 0 (loop user: 0.03, −0.01, −0.17). There is no weekly memory to wait for. The mean daily profile accounts for 64% of the loop user's shape variance and 73% of the injection user's. The rest is that day's meals. A child is less stereotyped: the profile accounts for 23%, and the closest days are 50 mg/dL apart.

**The distribution is full at about two weeks.** Energy distance from the first n days to a held-out last 12 days, divided by the distance between two random 12-day samples of the same user:

| days | loop user | second meal seed of the same user |
|---|---|---|
| 2 | 3.0× | |
| 5 | 2.1× | |
| 7 | 1.5× | |
| 10 | 1.2× | 1.2× is also where this stay's 80% of the gap closes |
| 14 | 0.93× | at the floor |
| 21, 28, 35 | 0.82× to 0.99× | flat |

The injection user and `adult#002` were at that floor by 7 to 10 days, the adolescent and the child by 5. The slow pair, the two meal seeds of the loop user, reached it at 14 days. Fourteen days is the length to generate. Twenty-one days is a margin. A 60-day stay adds Monte Carlo copies of a distribution the first two weeks already cover, including time below 70, time above 250 and the daily extremes, which are in the summaries the distance is computed on.

Overlapping 24-hour windows cut every hour are not extra samples. The independent count is the number of days.

## What to generate

Place users on a grid, then give each cell 14 days.

- The 30 published patients are real steps. Two adults with matched behaviour are already ten times farther apart, on the long stays, than two meal seeds of one adult.
- Loop versus injections is a larger step than a new patient.
- Inside one patient and one delivery mode, space the loop target by at least 10 mg/dL and the basal factor by at least 0.10, and the missed-bolus probability by at least 0.10. Those three mostly move the same glucose level, so two or three level strata cover them. Meal-size scale and dose factor add a weaker second axis at a step of about 0.20.
- 30 patients × 2 delivery modes × 2 or 3 level strata is about 120 to 180 users. Counting meal size and dose as a separate axis pushes a careful grid into the low hundreds. It does not produce thousands.
- v4's jitter (σ = 0.097 on the rates that vanish at the fasting steady state) sits at ratio 0.40. Copies of one published patient that differ only by that jitter are longer data for one user, and the length result caps that at 14 days.

Two random draws from the v4 ranges are, on average, about one minimum step apart in target and basal factor (the expected gap of two uniform draws is a third of the range width: 10 mg/dL and 0.10). A cohort of a few hundred random users therefore covers the grid once, with several users sharing a cell. Users who share a cell should contribute 14 days between them, not 14 days each. A cohort of several thousand, or of a few hundred carried out to many weeks, resamples cells the forecaster has already seen. Extending the useful stay past 14 days, and the row count that extension can support, is specified in [LONG_STAY.md](LONG_STAY.md).

## Against train.parquet

A draw of 80 v4 users for 14 days, compared with the 1,161 people in `data/input/metabonet/train.parquet` who have at least eight days of 200 or more sensor points. Numbers are in `VARIABILITY_VS_TRAIN.json`.

Across people, glucose already matches. The between-person standard deviation of the daily mean is 21.8 mg/dL synthetic against 21.0 real (104%). The median ratio over the seven glucose summaries (mean, standard deviation, minimum, maximum, time below 70, time above 180, time above 250) is 1.04, and the median ratio of the p10-to-p90 widths is 1.16.

Inside one person, synthetic days move about half as much. Median within-person day standard deviation, same seven summaries, is 52% of real. The daily mean moves 8.0 mg/dL against 20.9 (38%). Time above 250 moves 26% as much. Real successive days correlate 0.28; synthetic days do not (measured −0.18). The standard deviation of a real person's 14-day block means is 0.41 of that person's day-to-day standard deviation, so the long record wanders and a single synthetic fortnight does not.

Treatment logs are narrower. Carbohydrates per day have 52% of the real between-person standard deviation, because real p10 is 0 g and synthetic p10 is 100 g. Boluses per day have 15% (real p90 is 53, synthetic p90 is 8.6).

The spread across people is a property of the cohort, not of the row count. It is already matched for glucose at 80 users × 14 days = 322,560 rows, which is 0.24% of the 132,772,529 rows in `train.parquet`. Growing that file to the training file's row count would still leave day-to-day glucose scatter near half of real, and the bolus-count spread near 15% of real. The larger grid from the knob sweep, 180 users × 14 days = 725,760 rows (0.55%), does not widen the glucose spread further.

## Limits

One published adult, the loop on, behaviour at the midpoint, eleven days in the knob sweep. The 49-day stays are four adults plus one adolescent and one child. Sensor dropouts were left off. Correction boluses did not bind for this loop user, so that knob could still matter for someone on injections. Rare meal sizes beyond what fourteen summaries can see are not given a separate tail test; with the v4 meal-size scatter (σ = 0.13) a fortnight already holds a few dozen meals.
