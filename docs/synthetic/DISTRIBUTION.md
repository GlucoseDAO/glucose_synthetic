# How the synthetic cohorts moved, and where they still differ

Every row below is the 10th percentile, the median, and the 90th percentile across people. The real column is the same 149 fit people, seed 42, in every check. The gate is the synthetic median inside that real band. v1 is 300 people, v2 is 500, and v3 and v4 are the same 200 people for 10 days at seed 42. v4 infuses the same insulin as v3 at the same minute, so every glucose number is the v3 number.

## What each version changed

**v1.** The published UVA/Padova gut, every meal written down, and a dose at the carb ratio. The loop is the hand-rolled basal adjustment.

**v2.** People log only part of what they eat, give less than the carb ratio, and bolus late. This was the correction for two v1 failures: carbohydrates per day were far too high, and almost nobody spent time above 250 mg/dL.

**v3.** Three mathematical changes, written up in [REALISM_v3.md](REALISM_v3.md). Gut absorption and both emptying rates are multiplied by 0.55. Endogenous glucose production, `kp1` in `EGP = kp1 − kp2·Gp − kp3·X`, carries a 24-hour sine of amplitude 0.45 that peaks at 06:00. The chance a meal bolus is skipped is 0.20 to 0.45 instead of about 0.03 to 0.16.

**v4.** No change to the differential equation. Of the insulin a loop delivers above its scheduled basal, 35% is recorded as boluses of 2 units. The rest of that excess stays in the basal rate. Total insulin at each minute is the v3 total.

Two other pieces of math were measured on 32 people and not kept. Giving 35% of a "missed" meal dose anyway pulled the meal-rise median from 47 down to 38 (real 45, floor 28) and the coefficient of variation to 30.7 against a floor of 30.2, while the upper tail only moved from 79 to 71. Recording all of the excess basal as boluses left the glucose alone but put basal share on the real floor (median 32.5, floor 32.4) and the bolus median at 12 to 39, against a real median of 7.8. Restricting that full excess to a quarter of loop users raised the bolus 90th percentile only to 15 and left the median at 3.9.

## Medians

A median in bold failed the gate.

| metric | real | v1 | v2 | v3 | v4 |
|---|---|---|---|---|---|
| carbs per day, g | 119 | **245** | 149 | 154 | 154 |
| coefficient of variation, % | 35.7 | 32.4 | 31.9 | 32.8 | 32.8 |
| meal rise, mg/dL | 45 | 55 | **65** | 41 | 41 |
| mean absolute step, mg/dL | 4.1 | 3.5 | 3.7 | 3.5 | 3.5 |
| mean glucose, mg/dL | 153 | 124 | 138 | 144 | 144 |
| time above 250, % | 5.7 | **0.5** | 1.7 | 2.2 | 2.2 |
| time below 70, % | 2.3 | 6.0 | 3.2 | 3.9 | 3.9 |
| total daily insulin, U | 37 | 56 | 48 | 49 | 49 |
| time in 70–180, % | 70 | 84 | 76 | 71 | 71 |
| autocorrelation at 1 hour | 0.69 | 0.56 | 0.58 | 0.74 | 0.74 |
| basal share, % | 54 | 55 | 57 | 60 | 53 |
| boluses per day | 7.8 | 3.8 | 4.0 | 3.3 | 5.7 |
| time above 180, % | 27 | 9 | 18 | 25 | 25 |
| time below 54, % | 0.4 | 1.0 | 0.4 | 0.5 | 0.5 |

Autocorrelation is shown to two digits because one decimal hides the gate. The real 10th percentile is 0.58. v1's median is 0.56 and was marked outside. v2's is 0.58 and was marked inside. The one-decimal tables round both to 0.6.

## What each change did

**Logging and under-dosing (v1 to v2)** cut carbohydrates per day from 245 g to 149 g, into the real band of 37 to 185. Mean glucose rose from 124 to 138, toward 153, and time above 250 rose from 0.5% to 1.7%, across the real floor of 1.1%. Time above 180 rose from 9% to 18%, toward 27%. The same under-dosing, on a fast gut and a late bolus, pushed the meal rise from 55 to 65, through the real ceiling of 63. Hypoglycemia fell from 6.0% to 3.2% of the time below 70. Daily insulin fell from 56 U to 48 U, still above the real 37 U.

**Slower appearance and a dawn swing (v2 to v3)** brought the meal rise back through the band, from 65 to 41, beside the real 45. The four-hour excursion fell with it, and the peak stayed near 95 minutes, so the two-hour metric was not passed by moving the peak out of the window. Time in 70–180 went from 76% to 71%, against a real 70%. The one-hour autocorrelation went from 0.58, on the edge of the band, to 0.74, against a real 0.69. Mean glucose moved from 138 to 144. Time above 250 stayed inside, at 2.2%. The coefficient of variation, which a slow gut by itself had dropped to about 24, was held at 33 by the dawn sine. The wider missed-bolus rate is why the meal-rise upper tail, 109 in v2, is 79 in v3, and why boluses per day fell from 4.0 to 3.3.

**Relabeling loop insulin (v3 to v4)** does not move glucose, carbohydrates, or insulin totals. Basal share goes from 60% to 53%, against a real 54%. Boluses per day go from 3.3 to 5.7, against a real 7.8, and the 10th percentile rises from 2.4, which was under the real floor of 3.2, to 3.6.

## Where v4 still differs from real people

The gate passes. The shapes that do not:

| metric | real p10 / median / p90 | v4 p10 / median / p90 |
|---|---|---|
| meal rise, mg/dL | 28 / 45 / 63 | 21 / 41 / 79 |
| boluses per day | 3.2 / 7.8 / 62 | 3.6 / 5.7 / 8.3 |
| mean glucose, mg/dL | 123 / 153 / 177 | 125 / 144 / 180 |
| coefficient of variation, % | 30 / 36 / 43 | 27 / 33 / 41 |
| time above 250, % | 1.1 / 5.7 / 15.6 | 0.0 / 2.2 / 13.5 |
| carbohydrates per day, g | 37 / 119 / 185 | 104 / 154 / 211 |
| time below 70, % | 0.7 / 2.3 / 6.4 | 0.9 / 3.9 / 9.0 |
| mean absolute step, mg/dL | 2.9 / 4.1 / 5.4 | 2.9 / 3.5 / 4.3 |

The meal rise is centered and too wide. Fully covered meals rise less than a real meal, and skipped boluses still produce the long upper tail. Giving those skips a partial dose made the center worse and barely shortened the tail, which is why that term was left at zero.

Boluses per day are now near the real center and have no upper tail. The real 90th percentile is 62, which is an automated-delivery system writing a small bolus every few minutes. Gathering the loop's excess into 2-unit boluses cannot produce that count: the same excess broken into 0.5-unit boluses did reach a 90th percentile of 62, and it also moved the median to 39. That is a worse match to a real median of 7.8, so it was not kept. A quarter of loop users on those small boluses only lifted the 90th percentile to 15.

Mean glucose is still about 9 mg/dL low, time above 250 is about 3.5 points low, and the coefficient of variation is about 3 points low. Carbohydrates per day are about 35 g high, and time below 70 is about 1.6 points high, with an upper tail (9%) past the real 90th percentile (6.4%). The step-to-step change is smoother than real (3.5 against 4.1). These medians are inside the band. Moving any one of them in earlier probes pushed a neighbor out.
