# Current UVA/Padova generator capacity

## What exact model/version and virtual population are used, and how is it expanded?

### Takeaway

The repository uses `simglucose` 0.2.11, an open Python implementation of the 2008 UVA/Padova type 1 diabetes simulator. The original S2008 simulator had 300 virtual subjects, but `simglucose` exposes only 30 packaged parameter vectors—10 adults, 10 adolescents, and 10 children—and this repository samples those 30 repeatedly.

### Cited Findings

- `pyproject.toml` permits `simglucose>=0.2.11`, while `uv.lock` resolves exactly version 0.2.11. The installed distribution metadata also reports 0.2.11; the package itself has no `simglucose.__version__`, so generated metadata falls back to `"unknown"`. — [Dependency declaration](../../../../pyproject.toml); [resolved lock](../../../../uv.lock); [generation metadata code](../../../../src/synthetic/generators/uva_padova.py); [PyPI 0.2.11](https://pypi.org/project/simglucose/0.2.11/)
- `simglucose` describes itself as a Python implementation of the FDA-approved UVA/Padova 2008 simulator and ships 30 virtual patients in three equal age groups. Local inspection of `vpatient_params.csv` confirmed 30 rows with that split. — [simglucose 0.2.11 documentation](https://pypi.org/project/simglucose/0.2.11/); [repository loader](../../../../src/synthetic/generators/uva_padova.py)
- The full S2008 simulator described in the primary literature had 300 virtual subjects—100 in each age group—drawn from joint parameter distributions. S2013 later changed hypoglycemia/counterregulation behavior; this repository does not use S2013. — [Visentin et al., 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4074748/); [Kovatchev et al., 2009](https://pmc.ncbi.nlm.nih.gov/articles/PMC2681269/)
- The body is a 13-state, one-minute ODE: stomach solid and liquid glucose, intestinal glucose, plasma and tissue glucose, plasma insulin, insulin action on utilization, two delayed insulin-action states for production, liver insulin, two subcutaneous insulin compartments, and subcutaneous glucose. Its exogenous inputs are carbohydrate and insulin; only subcutaneous glucose is exposed before CGM sensor noise. — [simglucose patient implementation](https://github.com/jxx123/simglucose/blob/master/simglucose/patient/t1dpatient.py); [Dalla Man et al., 2007](https://doi.org/10.1109/TBME.2007.893506); [GIM model description](https://pmc.ncbi.nlm.nih.gov/articles/PMC2769591/)
- The cohort generator selects one of the 30 base patients, then applies lognormal jitter to seven named parameters. Because `kmax` and `kmin` share one draw, this is six independent jitter directions: joint gastric emptying (`kmax`,`kmin`), `kabs`, `Vmx`, `p2u`, `ki`, and `ksc`. The v4-v6 jitter standard deviation is 0.0968. — [S2008 backend](../../../../src/synthetic/generators/uva_padova.py); [v4 configuration](../../../synthetic/generator_config_v4.json)
- Each synthetic person also receives fixed behavior draws: loop versus injections, basal factor, carb-count error, missed-bolus probability, bolus timing, meal scale, snack probability, correction threshold, loop target, meal logging, dose factor, and sometimes autobolus share. The simulator adds meals, rescue carbohydrates, corrections, a hand-written basal-adjustment loop, sensor noise, and sensor gaps. — [S2008 backend](../../../../src/synthetic/generators/uva_padova.py)
- v5 adds day-scale target/basal need, a 28-day cycle, weekends, infusion-site blocks, illness, and exercise. v6 adds a shared seasonal climate affecting illness, food, uptake, dawn timing, exercise, site absorption, and missed boluses. These mutate `kp1`, `Vmx`, `Fsnc`, `ka1`/`ka2`, control target/basal, and input events; they do not add ODE compartments or new published patient vectors. — [v5 configuration](../../../synthetic/generator_config_v5.json); [v6 configuration](../../../synthetic/generator_config_v6.json); [S2008 backend](../../../../src/synthetic/generators/uva_padova.py)

### Inferences

- The defensible count of fixed metabolic parameterizations is 30. There are infinitely many numerical jitter draws, but existing probes do not support counting configured jitter draws as distinct bodies. — [variability report](../../../synthetic/VARIABILITY.md); [raw probe](../../../synthetic/VARIABILITY.json)
- The repository’s “120–180 users” are distinguishable body-policy-behavior cells: 30 packaged bodies × two delivery modes × two or three coarse glucose-level strata. They are not 120–180 independently calibrated physiologies. — [grid recommendation](../../../synthetic/VARIABILITY.md#L87-L96)
- The dependency is reproducible under the current lock, but `>=0.2.11` is not an exact source pin if the lock is regenerated. — [dependency declaration](../../../../pyproject.toml); [resolved lock](../../../../uv.lock)

### Gaps

- The provenance and selection rule for the 30 packaged rows relative to the full 300-subject S2008 population are not documented. The maintainer says they came from the 2008 academic MATLAB simulator, but does not establish that they are a representative subsample. — [Maintainer response](https://github.com/jxx123/simglucose/issues/26)
- No formal structural or practical identifiability analysis has been run for this repository’s observation scheme. The probe results below are empirical separability tests, not proof that an ODE parameter can be uniquely estimated from CGM and treatment logs. — [variability methodology](../../../synthetic/VARIABILITY.md)

## What is the scale and relevant schema of `train.parquet`?

### Takeaway

The current file has 132,772,529 rows, 1.158 GB (1.078 GiB), 1,183 IDs, and 37 columns. “Days” depends on definition: 461,015.7 five-minute row-equivalent days, 437,098 distinct person-calendar-days, or 369,956 quality-filtered person-days with at least 200 CGM values.

### Cited Findings

- Direct PyArrow metadata inspection on 2026-10-26 found 132,772,529 rows, 128 row groups, 37 columns, and 1,157,573,747 bytes. The row count matches the stored variability report. — [`train.parquet`](../../../../data/input/metabonet/train.parquet); [stored comparison](../../../synthetic/VARIABILITY_VS_TRAIN.json)
- A Polars scan of `id` and `date` found 1,183 IDs, 437,098 distinct `(id, calendar date)` pairs, timestamps from 2011-11-17 21:00 through 2027-07-14 15:30, and distinct-day p10/median/p90 of 92/354/705 per ID. — [`train.parquet`](../../../../data/input/metabonet/train.parquet)
- Raw rows divided by 288 give 461,015.7 nominal person-days. Per-ID row-equivalent p10/median/p90 are 91.1/353.1/784.5 days, explaining the rounded 91/353/785 figures in `LONG_STAY.md`. This differs from calendar days because the source corpus has missing and irregular observations. — [`train.parquet`](../../../../data/input/metabonet/train.parquet); [existing calculation](../../../synthetic/LONG_STAY.md#L40-L58)
- The repository’s stricter extraction retains 369,956 person-days with at least 200 non-null CGM readings and daily mean between 40 and 400 mg/dL; 1,161 IDs have at least eight such days. The JSON key says `train_people_with_14_days`, but the implementing threshold is `MIN_DAYS = 8`. — [stored result](../../../synthetic/VARIABILITY_VS_TRAIN.json); [extraction module](../../../../src/synthetic/uva_padova/variability_vs_train.py)
- The 37-column schema includes the forecasting core (`CGM`, `date`, `id`, `basal`, `bolus`, `carbs`, `insulin`), optional activity/environment channels, device/treatment metadata, and demographics. Parquet statistics show non-null coverage of 83.84% for CGM, 87.65% basal, 88.53% bolus, 66.32% carbs, 90.40% insulin, 0.655% heart rate, and 0.606% steps. — [`train.parquet`](../../../../data/input/metabonet/train.parquet)
- The synthetic writer emits 11 columns: `CGM`, `id`, `date`, `basal`, `bolus`, `carbs`, `source_file`, `is_test`, `insulin`, `heartrate`, and `steps`. It fills `insulin`, `heartrate`, and `steps` with NaN, leaving four modeled dynamic channels: CGM, basal, bolus, and logged carbohydrates. — [synthetic output schema](../../../../src/synthetic/generators/uva_padova.py)

### Inferences

- Even the stricter 369,956-day real denominator is about 68 times the 5,400-day upper working estimate for the synthetic grid. — [stored real-day count](../../../synthetic/VARIABILITY_VS_TRAIN.json); [grid estimate](../../../synthetic/VARIABILITY.md); [v5 horizon](../../../synthetic/LONG_STAY_PROBE.json)
- A dense synthetic file can match raw row count while covering fewer people, calendar regimes, and observed modalities. Missing synthetic insulin, activity, demographic, device, and context channels cannot be repaired by generating more CGM rows. — [`train.parquet`](../../../../data/input/metabonet/train.parquet); [synthetic output schema](../../../../src/synthetic/generators/uva_padova.py)

### Gaps

- This audit did not estimate independent forecasting windows after preprocessing. Overlapping windows are dependent, so both the raw row count and any naive window count exceed effective sample size. — [project plan](../../../synthetic/PLAN.md)
- Source-specific ID semantics and discontinuous episodes were not audited. — [`train.parquet`](../../../../data/input/metabonet/train.parquet)

## What did the variability, realism, long-stay, and seasonal probes establish?

### Takeaway

v4 matches coarse cross-person glucose realism but saturates within about 14 days and under-represents within-person drift. v5 raises useful stay to a provisional 30-day cap. v6 does not justify a year: it fails two realism metrics and its within-winter distribution is already at the sampling floor by 14 days.

### Cited Findings

- v4’s 200-person realism run passed all nine predeclared median-inside-real-p10–p90 gate metrics. Residual mismatches remained: boluses/day had no real upper tail (synthetic p90 8.3 versus real 62.0), carbohydrates were high, mean glucose and time above 250 were low, hypoglycemia was high, and point-to-point change was too smooth. — [v4 realism report](../../../synthetic/REALISM_v4.md); [distribution comparison](../../../synthetic/DISTRIBUTION.md)
- The gate checks only whether each synthetic median lies inside the real 10th–90th percentile band. It does not require matching tails, covariance, temporal dependence, or multimodality. — [gate implementation](../../../../src/synthetic/realism.py)
- v4 found no literal duplicate daily traces, but its day distribution saturated. The adult loop user’s prefix-to-tail energy ratio fell from 3.0 at two days to 1.5 at seven and 0.93 at fourteen, then stayed near the random-sample floor. Other tested users saturated in 5–10 days. — [variability report](../../../synthetic/VARIABILITY.md#L62-L82); [raw results](../../../synthetic/VARIABILITY.json)
- Against real data, v4 matched between-person daily-mean spread (21.8 versus 21.0 mg/dL), but within-person daily-mean SD was 8.0 versus 20.9 mg/dL; time-above-250 within-person SD was 26% of real; real lag-1 daily mean was 0.28 versus synthetic −0.18; and real 14-day block means wandered by 0.41 within-person SD. — [train comparison](../../../synthetic/VARIABILITY_VS_TRAIN.json); [interpretation](../../../synthetic/VARIABILITY.md#L98-L108)
- The initial 36-day v5 score on 16 people passed all nine realism metrics and reached within-person daily-mean SD 15.8, lag 1 of 0.34, between-person SD 21.0, and fortnight wander 0.31. This was explicitly not the planned 200-person gate. — [long-stay report](../../../synthetic/LONG_STAY.md#L155-L170)
- The longer v5 probe used eight people for 110 days. Its saturation ratio was 1.346 at 14 days, 1.124 at 30, 1.046 at 45, 0.970 at 60, and 0.869 at 90 against a threshold of 1.25. The script records the first tested length of at least 30 days at or below that threshold, so it reports 30 days. This supports “more than 14, exhausted by about 30,” not 90 useful days. — [probe output](../../../synthetic/LONG_STAY_PROBE.json); [saturation implementation](../../../../src/synthetic/uva_padova/long_stay_probe.py)
- The 365-day v6 probe used four people. It failed the realism gate for time in 70–180 mg/dL (median 53.8; real floor 56.9) and meal rise (25.2; real floor 28). January versus July was mildly separated at 1.397 times the floor, but cold-half versus warm-half was 0.581; within-winter was already 0.982 at 14 days and lower thereafter; first versus last winter month was 0.362. — [seasonal probe](../../../synthetic/LONG_STAY_SEASON.json); [interpretation](../../../synthetic/LONG_STAY.md#L135-L154)
- The proposed second-calendar check was not run. Independent seeds or calendars of the same body-policy cell therefore cannot currently be counted as additional users. — [long-stay conclusion](../../../synthetic/LONG_STAY.md#L170-L184)

### Inferences

- Numerical uniqueness is not continuing information growth: meal and sensor randomness can make every trace different while repeatedly sampling the same day distribution. — [variability report](../../../synthetic/VARIABILITY.md)
- The v5 30-day ceiling is the best current working estimate, but it extrapolates from eight long-stay users plus the earlier v4 behavior grid, not a large-cohort confidence bound. — [v5 probe](../../../synthetic/LONG_STAY_PROBE.json); [grid estimate](../../../synthetic/VARIABILITY.md)
- The year probe demonstrates seasonal contrast, not year-long novelty. Once winter and summer regimes are seen, later days repeat overlapping regimes. — [seasonal probe](../../../synthetic/LONG_STAY_SEASON.json)

### Gaps

- No repeated seeds or confidence intervals quantify uncertainty in the 14-day and 30-day saturation points. — [probe inventory](../../../synthetic/LONG_STAY.md)
- v5 saturation uses only daily mean glucose, time below 70, and time above 250; it may miss useful within-day shapes. v5 has not passed the intended large-cohort gate, and v6 failed its four-person gate. — [probe implementation](../../../../src/synthetic/uva_padova/long_stay_probe.py); [seasonal probe](../../../synthetic/LONG_STAY_SEASON.json)

## How many distinct metabolic parameterizations and useful person-days are supported?

### Takeaway

Evidence supports 30 fixed metabolisms, roughly 120–180 distinguishable body-policy-behavior cells, and at most about 30 useful days per cell under v5. The working ceiling is 3,600–5,400 useful person-days, or 1.04–1.56 million nominal five-minute rows; the upper end is only 1.17% of `train.parquet`.

### Cited Findings

- A different published adult was 2.7 times the meal-seed null on daily summaries; adult-to-adolescent and adult-to-child long-run distances were also far above same-user/two-seed distance. Published-patient identity is a demonstrated separator. — [variability report](../../../synthetic/VARIABILITY.md#L20-L39); [raw results](../../../synthetic/VARIABILITY.json)
- v4 jitter at sigma 0.10 scored only 0.40 times the meal-seed null; even sigma 0.25 scored 0.97 and did not clearly exceed a new meal sequence. Configured sigma 0.0968 therefore does not justify additional body counts. — [variability report](../../../synthetic/VARIABILITY.md#L40-L60); [v4 configuration](../../../synthetic/generator_config_v4.json)
- Among physiological perturbations, joint `kmax`/`kmin` ×1.40 reached a ratio of 1.2 and `Vmx` ×1.40 reached 1.1; `kabs` ×1.40, `ksc` ×1.50, `p2u` ×1.50, and `ki` ×1.50 remained at 0.37–0.57. These are sensitivity results, not formal parameter identifiability. — [variability report](../../../synthetic/VARIABILITY.md#L20-L60)
- Stronger separators were behavioral/control: loop versus injections 9.5 times null, loop target +10 mg/dL about 1.1 and +20 about 2.5, basal factor +0.10 about 1.0 and +0.20 about 1.6, missed-bolus probability +0.10 about 0.95 and +0.20 about 1.4, and meal scale +0.20 about 1.3. — [variability report](../../../synthetic/VARIABILITY.md#L20-L38)
- The repository therefore recommends 30 patients × two delivery modes × two or three coarse level strata = 120–180 distinguishable cells. It warns that target, basal, and missed bolus mostly move the same glucose-level axis and should not be multiplied independently. — [grid recommendation](../../../synthetic/VARIABILITY.md#L87-L96)
- At 30 days, 120–180 cells produce 3,600–5,400 person-days and 1,036,800–1,555,200 nominal rows. The v5 probe retained 251,564 of 253,440 nominal rows after gaps (99.26%); applying that retention gives about 1.544 million physically written rows at the 180-cell upper end. — [v5 probe output](../../../synthetic/LONG_STAY_PROBE.json); [dropout implementation](../../../../src/synthetic/generators/uva_padova.py)
- Counting only metabolic bodies gives 30 × 30 = 900 body-days, or 259,200 nominal rows. The larger ceiling counts useful treatment-policy and behavior contrasts as separate training users, not extra physiology. — [patient population](https://pypi.org/project/simglucose/0.2.11/); [grid recommendation](../../../synthetic/VARIABILITY.md#L87-L96)

### Inferences

- The most defensible present ceiling is approximately 1.54–1.56 million useful rows under the repository’s novelty criterion. It is an engineering estimate, not a mathematical limit: stochastic generation can create unlimited numerically different rows. — [v5 probe](../../../synthetic/LONG_STAY_PROBE.json); [long-stay methodology](../../../synthetic/LONG_STAY.md)
- “Low hundreds” may be possible if meal scale/dose becomes a separately validated axis, but no exact packing result supports raising the ceiling on that basis. — [variability report](../../../synthetic/VARIABILITY.md)

### Gaps

- A full packing analysis over all 30 patients, both delivery modes, coarse behavior levels, and v5 temporal processes has not been run. — [variability report](../../../synthetic/VARIABILITY.md)
- No second-seed/calendar result shows whether two calendars in one cell add information beyond a single 30-day stay. — [long-stay report](../../../synthetic/LONG_STAY.md)

## Do behavior, calendar, and noise add physiological information, and what governs effective dimension?

### Takeaway

They add trajectory diversity and may add useful forecasting examples, but they do not add new calibrated physiology. Effective dimension is constrained by one 13-state body family, 30 fixed joint parameter vectors, weakly observable jitter directions, a few coarse behavior/control axes, and only four modeled dynamic output channels.

### Cited Findings

- ODE-state dimension is 13, but state dimension is not data dimension. The generated observation is only CGM; basal, bolus, and carbohydrates are inputs/policy outputs. Plasma/tissue glucose, insulin compartments, gut contents, and remote action states remain latent. — [simglucose patient implementation](https://github.com/jxx123/simglucose/blob/master/simglucose/patient/t1dpatient.py); [synthetic output schema](../../../../src/synthetic/generators/uva_padova.py)
- The repository has no formal identifiability study. Its one-knob sweep asks whether changes survive meal-seed variability in daily summaries. It supports coarse observable directions—published-patient joint changes, delivery mode, a glucose-level/control axis, and a weaker meal/absorption axis—not a numeric intrinsic dimension. — [probe definition](../../../synthetic/VARIABILITY.md#L9-L18); [probe results](../../../synthetic/VARIABILITY.json)
- Meal timing/size, missed doses, controller actions, illness/exercise/site dates, and season alter exogenous forcing or time-vary existing parameters. These can be valuable conditional samples, especially for rare events, but remain trajectories on the same body-model support. — [generator design](../../../../src/synthetic/generators/uva_padova.py); [long-stay design](../../../synthetic/LONG_STAY.md)
- CGM noise and sensor gaps change only the observation process. Microbolus conversion in v4 changes labels without changing total delivered insulin or glucose. Neither creates a new metabolic response function. — [S2008 backend](../../../../src/synthetic/generators/uva_padova.py); [v4 realism report](../../../synthetic/REALISM_v4.md#L20-L26)
- The 2008 model omits explicit exercise, illness, stress, mixed-meal fat/protein, and modern automated-insulin physiology. Repository exercise/illness are parameter/input stand-ins, and a common gut-rate scale stands in for fat/protein; these extend scenarios, not mechanistic state space. — [model scope](../../../../src/synthetic/generators/uva_padova.py); [project plan](../../../synthetic/PLAN.md#L48-L67)

### Inferences

- Five dimensions must not be conflated:
  - **ODE states:** 13 latent dynamic states.
  - **Potential parameter directions:** dozens in the patient table, but only six independently jittered here.
  - **Empirically identifiable directions:** no formal count; most local jitter directions are weaker than meal-seed noise.
  - **Virtual-patient diversity:** 30 fixed joint vectors, expanded by behavior to about 120–180 useful cells.
  - **Observed channels:** four modeled dynamic channels, with only CGM being a body observation. — [cohort implementation](../../../../src/synthetic/generators/uva_padova.py); [variability report](../../../synthetic/VARIABILITY.md)
- Noise can improve robustness and behavior can diversify input-response contexts, but neither is independent physiology. Calendar processes count as useful days only until the same-cell saturation curve reaches its floor. — [variability probe](../../../synthetic/VARIABILITY.json); [v5 probe](../../../synthetic/LONG_STAY_PROBE.json); [seasonal probe](../../../synthetic/LONG_STAY_SEASON.json)

### Gaps

- No latent-rank, Fisher-information, parameter-recovery, or forecast-task mutual-information analysis gives a rigorous scalar intrinsic dimension. — [current probe inventory](../../../synthetic/PLAN.md)
- No downstream forecasting ablation shows that v5’s 30-day distributional novelty improves real-data validation, so “useful” here means non-redundant under the repository metric, not proven MARD gain. — [project plan](../../../synthetic/PLAN.md)

## Can the current generator reach 132,772,529 useful rows without repetition?

### Takeaway

**No, not under current evidence.** It can physically write that many stochastic rows, but it cannot support interpreting them as 132,772,529 non-repetitive, useful samples. A conditional “yes” would require thousands of separable body/calendar cells or multi-year non-saturating dynamics that current probes do not show.

### Cited Findings

- At 30 useful days, reaching 132,772,529 rows requires `ceil(132,772,529 / (288 × 30)) = 15,368` genuinely separable users. The evidenced grid has 120–180 cells, a shortfall of about 85× at the upper end. — [`train.parquet`](../../../../data/input/metabonet/train.parquet); [grid evidence](../../../synthetic/VARIABILITY.md#L87-L96); [30-day evidence](../../../synthetic/LONG_STAY_PROBE.json)
- Holding 180 cells fixed would require 2,561.2 nominal days per cell, about seven years. v5 saturates around 30 days, and v6 did not establish even one useful year; its annual climate repeats by construction. — [long-stay probe](../../../synthetic/LONG_STAY_PROBE.json); [seasonal probe](../../../synthetic/LONG_STAY_SEASON.json); [season design](../../../synthetic/LONG_STAY.md#L90-L130)
- Exact ceiling arithmetic differs slightly from `LONG_STAY.md`: the target requires 15,368 users at 30 days, 5,123 at 90, 2,562 at 180, and 1,264 at 365 when partial users are rounded up. The note reports 15,334, 5,122, 2,561, and 1,263; those should not be reused as exact counts. — [existing table](../../../synthetic/LONG_STAY.md#L45-L58); [`train.parquet`](../../../../data/input/metabonet/train.parquet)
- Even the complete upstream S2008 population had 300 parameter vectors, far below 15,368, and the current package exposes only 30. Access to all 300 would improve breadth but would not by itself close the gap. — [S2008 population](https://pmc.ncbi.nlm.nih.gov/articles/PMC2681269/); [simglucose population](https://pypi.org/project/simglucose/0.2.11/)

### Inferences

- **Raw-row goal:** yes, mechanically. More seeds, calendars, and days can always produce different numeric values. — [generator implementation](../../../../src/synthetic/generators/uva_padova.py)
- **Useful-information goal:** no. Beyond roughly 30 days per validated body-policy cell, current evidence says the generator resamples the same low-dimensional support. — [v5 probe](../../../synthetic/LONG_STAY_PROBE.json); [long-stay conclusion](../../../synthetic/LONG_STAY.md)
- **Conditional path to yes:** demonstrate about 15,368 separable 30-day cells, a much larger independently calibrated virtual-patient population, or new physiological processes/channels whose saturation stays above the same-user floor while a large-cohort realism gate passes. None is established now. — [long-stay criteria](../../../synthetic/LONG_STAY.md); [variability criteria](../../../synthetic/VARIABILITY.md)
- The dominant **structural bottlenecks** are 30 packaged bodies, one glucose observation from a 13-state model, four varying output channels, weak observability of most jitter directions, absent validated physiology, and no second-calendar separation. The main **tunable gaps** are behavior tails, longitudinal amplitudes, site/illness/exercise rates, seasonal coupling, and sensor/dropout realism; tuning may improve coverage but cannot by itself create thousands of independent metabolisms. — [cohort implementation](../../../../src/synthetic/generators/uva_padova.py); [distribution audit](../../../synthetic/DISTRIBUTION.md); [long-stay report](../../../synthetic/LONG_STAY.md)

### Gaps

- A definitive upper confidence bound requires replicated saturation and separation over the whole candidate grid. The current 1.04–1.56 million range is the most defensible working ceiling from existing evidence, not a theorem. — [probe inventory](../../../synthetic/LONG_STAY.md)
