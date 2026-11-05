# Longer stays: a month or more of useful data per user

## Result and scope

This is evidence for the `uva-padova-s2008` backend, not a roadmap for every
synthetic model. The working result is a useful stay of about 30 days. v6 does not
support a year-long cohort, and current S2008 output must not be presented as a
132.8-million-row-capacity generator. Cross-family decisions live in
`docs/research/model_capacity/REPORT.md`.

The current generator fills one user's day-cloud in about 14 days. After that, another day redraws the same distribution, and a file the size of `data/input/metabonet/train.parquet` would be that redraw repeated. This note is the change that makes a stay of at least one month, and if the measurement allows it several months, still add new days. The numbers it has to beat are in [VARIABILITY.md](VARIABILITY.md) and `VARIABILITY_VS_TRAIN.json`.

`train.parquet` has 132,772,529 five-minute rows. That is 461,016 person-days. A median training person has about 353 days; the 10th percentile is about 91 days and the 90th is about 785. Eighty synthetic users for 14 days are 322,560 rows, 0.24% of that file. The behavior grid of about 120 to 180 users for 14 days is 725,760 rows, 0.55%.

## What has to be true of a long stay

A day is useful when it is not a redraw of the days already kept for that user. On the current generator the test is the energy distance from the first n days to a held-out tail of the same user, divided by the distance between two random samples of that user. The ratio is about 3 at 2 days, 1.5 at 7, and at the floor by 14. Daily means have no autocorrelation (measured −0.18). Real successive days correlate 0.28, and a real person's 14-day block means still wander by 0.41 of the day-to-day standard deviation.

The within-user standard deviation of the daily mean is 8.0 mg/dL synthetic and 20.9 real. The spread across people already matches (21.8 against 21.0) and is not the target of this change.

White noise on each glucose point does not lengthen the useful stay. Over 288 steps it averages out of the daily mean, and it leaves the correlation between days at zero. The addition is a small set of multipliers on parameters the differential equation and the loop already use, held for hours or days and then moved. `simulate_person` already rewrites `kp1` every minute for the dawn sine. The same hook carries the terms below.

## The terms

Each term is one field on `Tuning`, so a failed amplitude is a JSON edit. The long-run mean of every multiplier is 1, and the long-run mean of the target offset is 0. A fortnight or a month of one user must not drift into a different person. The spread across people stays near 21 mg/dL.

| Term | What moves | Memory | Job |
|---|---|---|---|
| Insulin-need factor | That day's loop target and scheduled basal | AR(1) from day to day, correlation about 0.5 | Raise the daily-mean scatter from 8 mg/dL toward 21, and the lag from 0 toward 0.28. A permanent target shift of 10 mg/dL already moves the daily mean by about 8 mg/dL. The loop cancels a pure `Vmx` change by raising basal, so the offset goes on the target and the scheduled basal, which the loop will not fight |
| Weekend meals | Meal size up and dinner later on two fixed days of each week | 7 days | A week-scale pattern the AR(1) does not have. Real lag 7 of the daily mean is part of the block wander |
| Infusion-site step | Subcutaneous appearance `ka1` and `ka2`, scaled together | A new draw every 2 to 4 days, held until the next site | Absorption changes in blocks of days. The loop sees them only through glucose. In the 2008 model `ki` is the delay of insulin's effect on production, not the site |
| Illness | `kp1` up, `Vmx` down, a higher chance of a missed bolus, and a higher loop target for those days | 2 to 4 days, on the order of one episode per month | The day-to-day scatter of time above 250. The target move is required because the loop cancels a pure `kp1` or `Vmx` change by raising basal |
| Exercise | Extra glucose uptake for 30 to 90 minutes, then a higher `Vmx` for a few hours, basal suspended for the bout | A few bouts a week, person-level rate and preferred time of day | Lows and the hour after activity. The 2008 model has no exercise compartment. This is a stand-in, as `gut_scale` is a stand-in for fat |
| 28-day cycle | A sine added to the insulin-need factor, random phase per user | 28 days | Drift inside a month. A 14-day stay sees a slope. A two-month stay sees a full swing |
| Season | A shared climate on the rates of illness, evening meals, outdoor exercise, the dawn clock, and the infusion site | One year, the same months for every user | The 365-day sine on the target stays at 0. A month of that sine is a constant offset, and a constant offset is another person. The climate is specified below and is off for stays under two months. A second year repeats it |

Compression lows, a short nighttime drop on the reported glucose only, roughen the step-to-step change (synthetic 3.5 mg/dL, real 4.1). They do not lengthen the stay. They wait until the metabolic terms are scored, and they are added only if that gap is still open.

## How long a user stays useful

The insulin-need factor on its own makes neighboring days depend on each other. Its stationary distribution is still a single cloud, and that cloud can fill in a few weeks. Illness, exercise, the site step, and the 28-day cycle enlarge the cloud, because a day is now a different object after an illness or on the rising half of the cycle. The climate enlarges it again: a winter month is a different mix of those objects from a summer month, and the mix repeats the following year.

The useful length is measured, not assumed. Twelve users, mixed published patients, loop and injections, run for 180 days with the terms above. The same curve as in [VARIABILITY.md](VARIABILITY.md): energy distance from the first n days to a held-out tail, at 14, 30, 45, 60, 90, 120, and 150 days. Also the lag of the daily mean at 1, 7, and 28 days.

- The first bar is 30 days still above the floor. That is the minimum useful month.
- The aim is 90 to 180 days. Several months is the result if the curve is still falling there.
- A second year is not generated unless a stay that long is actually run and the second pass through the seasonal sine is still above the floor. The sine itself repeats every 365 days.

## Rows, and the training file

Useful rows are (distinct users) times (useful days) times 288. Distinct users start as the present grid, about 120 to 180: thirty published patients, loop or injections, and two or three levels of glucose. Jitter at the v4 σ of 0.097 does not add a body. Copying a cell with a new meal seed does not add a user; that was the 14-day result, and it stays true for the fast part of the day.

| Useful days per user | Users that fill 132,772,529 rows | Rows from 180 users | Share of `train.parquet` |
|---|---|---|---|
| 14, today | 32,930 | 725,760 | 0.55% |
| 30 | 15,368 | 1,555,200 | 1.2% |
| 90 | 5,123 | 4,665,600 | 3.5% |
| 180 | 2,562 | 9,331,200 | 7.0% |
| 365 | 1,264 | 18,921,600 | 14% |

Required-user counts use `ceil(132_772_529 / (days × 288))`.

A month from the current grid is about 1.6 million rows. Several months is about 5 to 9 million. Neither is the training file. Filling 132,772,529 rows at a 90-day horizon takes about 5,100 users. At a full year it takes about 1,300.

Those extra users are not new metabolisms. They are new calendars on the same grid: a different phase of the 28-day cycle, a different start date on the shared climate, and a different set of illness, exercise, and site dates. A calendar counts as a new user only when a second seed of the same parameters, run for the useful length, sits further from the first seed than two halves of one stay. If it does not, the second calendar is more days of the first user, and the row count stops at the grid times the useful length. That ceiling is then a few million to about 19 million rows, 1% to 14% of `train.parquet`, and the rest of the training file is not matched.

If the calendars do separate, the corpus that matches the training file without a second copy of any stay is:

- 1,264 users for 365 days, if the saturation curve is still falling at a year, or
- 5,123 users for 90 days, if the curve has reached the floor by then.

The generator writes the smaller of those two that the curve supports, and not more. Generating 132,772,529 rows after the curve has floored repeats the stays and does not add the day-to-day scatter the training file has.

## So the result does not degrade

Scored on about 80 people before any large file is written. The same nine-metric gate as v4. On top of the gate:

- The between-person standard deviation of the daily mean stays within 10% of 21 mg/dL. The long-run mean of each multiplier is what keeps a long user inside that band.
- The within-person standard deviation of the daily mean moves from 8.0 toward 20.9. Fifteen is the first bar. Overshooting past the real 20.9 is a failure as well: the coefficient of variation is already close to the bottom of the real band.
- Lag 1 of the daily mean lands between 0.15 and 0.35.
- Time above 250 inside one user moves from 26% of the real day-to-day scatter toward at least 60%, without pushing the cohort median through the real ceiling.
- Time below 70 does not rise to pay for exercise. The synthetic median is already 3.9% against a real 2.3%.

An amplitude that breaks one of these is reduced. It is not kept because a longer file would be convenient. `jitter_sigma`, the published patients, and the v4 behavior ranges stay put. They set the spread across people.

## Order

1. Insulin-need AR(1) on target and scheduled basal. Resimulate 80 people for 60 days. This term alone may carry the month.
2. Weekend meals and the infusion-site step. Rescore lag 7 and the wander of fortnight means (real block means move by 0.41 of the day-to-day standard deviation).
3. Illness, then exercise, each scored once against time above 250 and time below 70.
4. The 28-day cycle. This is the term that makes a second month different from the first.
5. The seasonal climate below, and only in the 180-day probe. It is off for any cohort whose stays are under two months. `season_amplitude` stays 0.
6. The 180-day saturation curve on twelve users. The useful length D is the first point at or under the floor, and at least 30. Once the climate is on, D is read from the within-season distances in that section. The prefix-to-tail curve is then only a description, because a winter prefix and a summer tail look far apart even when a second winter would match the first.
7. The second-calendar check on a handful of cells. That check sets the user count. The file is then (users) times D times 288 rows, capped at 132,772,529.

The code is the minute hook in `simulate_person` and new fields on `Tuning`. The body model stays the 2008 UVA/Padova patient.

## Season is a climate on the other terms

`season_amplitude` stays 0. A target offset that barely moves inside a month is another person, and the spread across people is already at the real 21 mg/dL. Season is the year moving the rates the other terms are drawn from. A winter month is one mix of illness, meals, exercise, dawn, and site changes. A summer month is the opposite mix. The glucose level is whatever those rates leave behind.

The calendar is shared. Day 0 of a stay is a calendar date, and January is cold for every user. The 28-day cycle keeps a private phase. A private phase on the climate would put one user's winter in another user's June, and the file would not contain a winter.

Cold is `cos(2π (day of year − 15) / 365)`. It is 1 in mid-January, −1 in mid-July, and averages 0. A rate multiplier is `1 + amplitude × cold`. A clock shift is `amplitude × cold` minutes. The amplitude stays small enough that every multiplier is positive. Over 365 days each multiplier averages 1 and each clock shift averages 0, with the same recentering the basal multiplier already uses. A stay shorter than two months leaves every seasonal amplitude at 0. A person simulated only in January would carry the winter rates for the whole stay and would widen the spread across people.

The amplitudes below are one climate, for the first 180-day probe. If the between-person bar breaks, the meal amplitude and the illness amplitude come down together.

| Coupling | Field | First amplitude | What it changes |
|---|---|---|---|
| Illness rate | `season_illness` | 0.50 | `illness_per_30d` is 1.5 in mid-January and 0.5 in mid-July. Episode length stays the configured range. This is the cold raising the rate of illness |
| Evening food | `season_meal` | 0.08 | Dinner grams and the evening-snack probability. Mid-January is 1.08, mid-July is 0.92. Breakfast stays on the dawn clock. The extra winter food is the thermoregulatory meal, eaten when the day is cold, so it lands in the evening |
| Cold-induced uptake | `season_fsnc` | 0.03 | `Fsnc` on minutes that are not an exercise bout. Winter clears a little more glucose with no bout; summer sits slightly under 1. This is the thermoregulatory term that is not eating. It goes to 0 if time below 70 leaves the band |
| Dawn and breakfast | `season_dawn_minutes` | 60 | The `kp1` peak and the breakfast hour move by the same amount. January breakfast is an hour later than the person's base hour, July an hour earlier. The dawn peak is 06:00 when this field is 0. Moving the meal alone would open a gap between production and breakfast and would read as a new metabolism |
| Dawn size | `season_dawn_gain` | 0.15 | `egp_circadian` is larger in the dark months and smaller in the light ones. v5 sets it to 0.45, so that amplitude is about 0.52 in mid-January and about 0.38 in mid-July. `egp_circadian × (1 + season_dawn_gain)` stays below 1, which keeps the `kp1` multiplier positive |
| Outdoor exercise | `season_exercise` | 0.40 | Warm months raise the weekly rate, cold months lower it. The preferred hour moves earlier in summer and the bout runs longer, by `season_exercise_clock` (45 minutes at midsummer, the opposite in January). Weather is when sport happens |
| Who is outdoor | `season_outdoor_fraction` | 0.5 | Drawn once per person. Indoor people keep the flat v5 rate, so winter is not a sedentary copy of the same month for every user |
| Where the summer bouts sit | `season_weekend_bout` | on | For an outdoor person, a warm week places one bout on the weekend and the rest of that week's count on weekdays. The expected count stays the modulated rate. A cold week keeps the same count on weekdays |
| Site, cold and heat | `season_site` | 0.08 | The day's `ka1` and `ka2` multiplier averages `1 − season_site × cold`: slower appearance in the cold, faster in the heat, 1 over the year. On warm days the drawn factor also decays across the 2 to 4 days of wear and resets at the next site. The wear is recentered so its average equals that day's climate value. A hot week is a fading site, and the next site starts clean, which keeps it distinct from an illness |
| Missed boluses | `season_miss` | 0.10 | The person's miss probability on days that are not illness. A small rise in the dark months. Time above 250 is the scatter this can break |
| Sensor gaps | `season_dropout` | 0 | `dropouts_per_day` higher in the heat. Scored on gap length when the metabolic climate has already passed. It stays 0 in the first probe |

Illness, evening food, the dawn clock, and outdoor exercise are the four with a direction. Site absorption, the baseline miss rate, cold-induced `Fsnc`, and sensor gaps are weaker, and each can be set to 0 without touching the four.

`Vmx` and body weight get no season. A slow `Vmx` change is met with more basal, which is why illness had to move the loop target, and a body-weight sine is a target offset under another name. Shivering as a nighttime bout is left out: time below 70 is already above the real median. Alcohol, dehydration, and a renal threshold are left out. The 2008 model has no compartment for them.

Two calendars are not sines. Both stay off in the first probe.

Late December is the same dates for every user. Dinner takes a further 0.15 on top of the seasonal meal scale, and the miss probability steps up for that week. A sine cannot make that week. A second year repeats it exactly, so it does not lengthen the stay past a year. It does make late December a different object from a random winter week.

A summer week is drawn once per person inside July and August. Weekdays in that week use the weekend meal clock. The week is private, so the cohort does not share an August shutdown. Child and adolescent patients get a school calendar only after the adult climate has been scored once. In term, breakfast stays early and a weekday bout sits in the afternoon. In the long summer break, and in a short winter break, breakfast moves later than the adult dawn shift, the snack probability rises, and the weekday bout drops. That slice is scored on the child and adolescent patients alone. The pooled gate can pass while the children are wrong.

The saturation curve has to change before a climate is called useful. The present tail is the last 14 days. A stay that opens in January has a winter prefix and a summer tail, and the energy distance stays large because the seasons differ, including when a second January would match the first. The climate probe reports three distances on the same day summaries, and adds the breakfast hour, the hour of the morning glucose rise, and carbohydrates per day, because a pure clock shift can leave the mean, time below 70, and time above 250 alone:

- a winter month against a summer month of the same user, which should clear the floor;
- a winter month against the other winter days of the same user, which is the within-season floor;
- the existing prefix curve, read as a description.

Useful length is how long the within-season distance stays above its floor. The aim is a winter that is still moving relative to the previous winter. A full second year is generated only when that curve is still falling at a year. The shared December week matches exactly and does not count.

The between-person standard deviation is taken on each person's mean over the whole 180 days. A 30-day slice is not the bar while the climate is on. The winter-minus-summer contrast in illness episodes per 30 days, carbohydrates per day, and exercise bouts per week is reported before any saturation number. If carbohydrates per day or time below 70 leave the real band, `season_meal`, `season_fsnc`, and `season_exercise` come down. There is no glucose-offset knob to repair them.

`generator_config_v5.json` keeps every seasonal amplitude at 0. The climate is `generator_config_v6.json`. Late December and the private summer week stay off, as does `season_dropout`. The first score is four people for 365 days from 1 January, seed 21, in `LONG_STAY_SEASON.json`.

## What the year-long probe showed

Four people, one of them outdoor, 365 days, 31 minutes. This is not a gate. Two of the nine metrics fell outside the real band: time in range 70–180 (median 53.8, real floor 56.9) and meal rise (median 25.2, real floor 28). Mean glucose, time below 70, time above 250 and carbohydrates per day stayed inside. Within-person SD of the daily mean was 20.6, against the real 20.9. Lag 1 was 0.25. Between-person SD on four year-long means was 12.9, which is too few people to read against 21.

The climate moved the rates it was given. Illness and exercise are the cold half of the year against the warm half. The clock, carbohydrates and the glucose mean are January against July.

| Contrast | Cold | Warm |
|---|---|---|
| Illness episodes per 30 days | 1.80 | 0.66 |
| Exercise bouts per week, the one outdoor person | 1.61 | 2.50 |
| Breakfast hour | 8.75 | 6.83 |
| Hour of the morning glucose rise | 6.75 | 6.35 |
| Carbohydrates per day | 139 | 145 |
| Mean glucose | 185 | 173 |

Illness is about three times as common in the cold half. Breakfast moves by about two hours, which is the dawn shift. The outdoor person's summer week has more bouts. Carbohydrates do not: an 8% dinner scale is smaller than the noise of four people, and July came out 6 g higher. Mean glucose is 12 mg/dL higher in January, from the illness, with time below 70 still inside the band.

That is not enough to make a year useful. The within-winter energy distance, on the daily mean, time below 70, time above 250, carbohydrates, breakfast hour and the morning rise, is already at the floor at 14 winter days (ratio 0.98) and stays under it out to 150 winter days. The first 30 winter days against the last 30 is 0.36 of that floor, so the second winter matches the first. January against July is 1.40, just over the 1.25 floor, so one winter month and one summer month are mildly different objects. The whole cold half against the whole warm half is 0.58, under the floor: the shoulders overlap. The prefix-to-tail curve, whose tail is December, is 1.62 at 14 days, 1.02 at 30, and 1.04 at 330. It does not open again late in the year.

A stay that covers January and July is a slightly wider cloud than a winter month. After both have been seen, another day redraws one of them. 365 days does not stay above the floor. v6 is not a cohort file. The amplitudes stay where they are until a larger probe is worth running; raising them to force the January–July distance up would push time in range, which is already under the real floor on these four people.

## What was implemented

The terms above are fields on `Tuning` and are off unless a config sets them, so `generator_config_v4.json` still builds the v4 cohort. `generator_config_v5.json` turns them on. The v4 behaviour ranges, `jitter_sigma`, and the published patients are unchanged. v5 leaves every seasonal amplitude at 0. v6 is the climate, and the year-long probe above is why it is not a cohort file. Compression lows were not added: the step-to-step gap is still open (synthetic median about 3.6 mg/dL against a real 4.1), and time below 70 is already above the real median, so a false nighttime low would buy the step gap by making that worse.

Scored with `synthetic.uva_padova.long_stay_probe`, 16 people for 36 days, seed 7, against the real bands stored in `REALISM_v4.json`. This is not a 200-person gate.

| Check | Bar | Result |
|---|---|---|
| Nine-metric realism gate | synthetic median inside the real 10th–90th band | passed on all nine |
| Between-person SD of the daily mean | within 10% of 21 mg/dL | 21.0 |
| Within-person SD of the daily mean | at least 15, and not past 20.9 | 15.8 (was 8.0) |
| Lag 1 of the daily mean | 0.15 to 0.35 | 0.34 |
| Time above 250, day-to-day SD inside one user | from 26% of real toward at least 60% | 53% of the real 7.3 |
| Time below 70, cohort median | does not rise to pay for exercise; v4 was 3.9% | 4.5%, still inside the real band (real 90th is 6.4%) |
| Fortnight-mean wander | real block means move by 0.41 of the day-to-day SD | 0.31 |

A larger illness target, 20 mg/dL instead of 12, moved the time-above-250 scatter to 56% of real and pushed lag 1 to 0.37, outside the band, so it was put back.

Eight other people were then run for 110 days (seed 11). The energy distance is on three day summaries — the daily mean, time below 70, and time above 250 — from the first n days to a held-out tail of 14 days, divided by the distance between two random samples of that user. The same-user floor used here is 1.25 times that random-sample distance.

| Days in the prefix | Ratio to the floor |
|---|---|
| 14 | 1.35 |
| 30 | 1.12 |
| 45 | 1.05 |
| 60 | 0.97 |
| 90 | 0.87 |

The useful stay on these summaries is 30 days. Fourteen days is still above the floor, which the previous generator was not, and by 30 days a further day matches the tail. Ninety days is already under the floor, so a second and third month repeat the first. `season_amplitude` stays 0. The climate that replaces it was scored afterwards, on four people for 365 days, and that year does not stay above the floor either. The second-calendar check was not run. Until it is, extra seeds of the same body are not counted as new users, and the corpus that does not repeat a stay is the behaviour grid times 30 days times 288 rows. For 180 users that is 1,555,200 rows, 1.2% of `train.parquet`. Filling that file would repeat stays. The full file was not generated.
