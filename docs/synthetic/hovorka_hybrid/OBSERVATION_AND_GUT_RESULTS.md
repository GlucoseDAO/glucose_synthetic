# Hovorka V6: sensor decomposition and isolated gut routing

Date: 2026-10-29. **Sensor retuning is not supported as a solution. The existing
fast gut route is a promising physiological component, but is not yet a
replacement for V3.** It improves movement at multiple time scales without
increasing noise, with a meal-response overshoot still to resolve.

## Calibration diagnosis

The remaining five-minute smoothness gap might reflect sensor assumptions,
input/treatment variability or physiological response. Observed CGM alone
cannot uniquely identify those contributions. We measured mean squared glucose
increments D(k) at 5, 10, 15, 20, 25, 30, 45 and 60 minutes, requiring finite
endpoints and the correct elapsed time. No gaps are filled. Each person's curve
is computed first, then the population median; people receive equal weight.

For diagnosis, we fit two explicit local hypotheses on **days 1–7 of the 16
calibration people, using only 5–30-minute lags**:

- Constant local random slope: D(k) = v k² + 2 s²(1−phi^k).
- Integrated stationary OU slope: D(k) =
  2 v tau [k−tau(1−exp(−k/tau))] + 2 s²(1−phi^k).

Time is measured in five-minute steps. The first term is a local glucose-signal
hypothesis, not an added Hovorka state; the second is an AR(1) observation-error
hypothesis. A finite tau/phi grid and nonnegative least squares fit the two
variance coefficients. Days 8–14 and 45/60-minute lags are diagnostics; the
sensitivity arm uses the first week's fit unchanged.

The constant-slope approximation selects the phi=0.98 grid boundary and sensor
SD **21.73 mg/dL**. It overpredicts the first week's 60-minute MSD by 38%.
Allowing the slope to evolve gives a much smaller fitted sensor SD **3.71**,
phi **0.60**, and slope correlation time about **23 minutes**; its 60-minute
prediction is 4% above the first-week observation and 9% below the second week.
The normalized fit residual falls from 0.0765 to 0.0107.

This does **not** identify the sensor. Fits within an explicitly descriptive
0.01 absolute residual tolerance span sensor SD **2.01–19.32** and phi **0–0.98**.
A separate second-week fit selects SD **1.87**, phi **0**, despite a similar
slope time scale. That instability rules out treating the optimum as a measured
sensor specification. It also shows why fitting an inadequate signal model can
mistakenly assign physiology to large persistent observation error.

## Controlled experiments

All arms keep V3's 80 selected configurations, response axes, food, planned
doses, treatment rules and calendars. Each has two 60-day scored calendars
after seven burn-in days. All configurations are audited. The baseline replays
every original glucose, carbohydrate, basal and bolus value within 1e-10.

1. **Sensor sensitivity:** change only stationary sensor SD/phi from 5/0.85 to
   the first-week estimate 3.71/0.60, retaining the exact standardized V3
   innovations. The causal controller sees this observation, so delivered
   corrections and rescue decisions may change. This is an uncertain-model
   sensitivity check, not a qualified sensor replacement.
2. **Fast gut route:** retain the original V3 sensor process and route 40% of
   physical meal carbohydrate through the upstream fast input, 60% through its
   slow input. This isolates the component already bundled into V4. Carbohydrate
   mass, perceived counts, logging and planned doses are unchanged. Rescue food
   remains fast. No upstream equation or new organ/state is introduced.

The fast-route run was chosen after inspecting the sensor result. It is an
explicit developmental follow-up, not an untouched confirmation. The fraction
0.4 was an existing V4 setting; it was not optimized against these audit results.

| Measure | V3 control | Sensor sensitivity | 40% fast gut route |
|---|---:|---:|---:|
| Broad realism checks, calendars 1 / 2 | 8/9 / 8/9 | 8/9 / 8/9 | **9/9 / 8/9** |
| Five-minute absolute step, mg/dL | 2.814 / 2.868 | 3.198 / 3.245 | **2.981 / 3.020** |
| Meal rise, mg/dL | 54.13 / 57.12 | 54.50 / 55.69 | 66.28 / **69.08** |
| Time below 70, % | 0.347 / 0.362 | **0.237 / 0.275** | 0.446 / 0.469 |
| Within-person daily-mean SD, mg/dL | 18.31 / 18.52 | 18.12 / 19.18 | 18.00 / 18.64 |
| Between-person daily-mean SD, mg/dL | 26.29 / 26.48 | 26.39 / 26.42 | 26.09 / 26.23 |
| Numerical survivors, calendars 1 / 2 | 67 / 66 | 67 / 67 | 66 / 63 |
| Common numerical survivors | 61 | 62 | 58 |
| Clinical profiles among common survivors | 16 | 16 | 16 |
| Parent-profile grouped classifier AUC | 0.701 | 0.715 | **0.673** |
| Shape precision proxy | 0.656 | **0.531** | 0.688 |
| Shape coverage proxy | 0.641 | **0.516** | 0.625 |

The movement reference has median 3.827 and p10 2.878 mg/dL. The sensor change
crosses that broad threshold but exchanges the movement failure for too little
time below 70 (real p10 0.343%). It also harms day-shape coverage. The fast route
crosses the movement threshold in both calendars; its second calendar instead
slightly exceeds the meal-rise reference p90 of 67.3 mg/dL. It preserves daily
population spread, but does not establish more day-to-day variability or greater
real-pattern coverage.

Classifier results keep all template variants of one clinical source together.
Shape diagnostics use the same 32 sampled configurations and real people,
four complete days each, plus the existing two-sided real/real distance floor.
The encoder saw overlapping source families and standardizes glucose level and
scale. These proxies have no uncertainty bounds, are exploratory, and cannot
be multiplied by rows to estimate useful data. Small proxy/AUC movements are
not proof of general improvement.

## Multi-lag evidence

First-calendar median MSD, in (mg/dL)²:

| Elapsed time | Real observed CGM | V3 observed | Sensor sensitivity observed | Fast-route observed |
|---|---:|---:|---:|---:|
| 5 minutes | 32.1 | 14.0 | 17.3 | 16.5 |
| 30 minutes | 625.8 | 241.4 | 235.2 | **321.0** |
| 60 minutes | 1640.6 | 744.4 | 720.0 | **939.9** |

Sensor retuning improves only the shortest-lag movement and leaves the longer
gap unresolved. Fast routing increases clean-signal 30-minute MSD from
209.3 to 289.1 in calendar 1 and 225.5 to 293.0 in calendar 2. A paired bootstrap
over the 16 originating clinical profiles, keeping related configurations and
both calendars together, gives a median per-configuration clean 30-minute MSD
ratio **1.37**, with percentile interval **1.26–1.49**. This quantifies the
conditional simulated mechanism effect, not physiological truth or forecasting
usefulness. Real latent glucose is unavailable, so observed-versus-clean gaps
cannot be assigned entirely to physiology.

![Multi-lag glucose movement](OBSERVATION_MULTILAG.png)

## Capacity and next decision

Keep V3 as the working baseline and keep **fast/slow absorption as the next
component to calibrate**. The appropriate next bounded experiment jointly fits
the absorption split and existing gut-response timing on calibration calendars,
with food, sensor and controller assumptions frozen. It must constrain meal rise
as well as multi-lag movement; maximizing the five-minute step alone is the wrong
objective. Preserve clinical quotas, then test numerical/stress survival, fresh
calendars and real-pattern coverage. Do not enlarge the population until these
checks pass. The current 40% fraction is a mechanism hypothesis, not a known diet
composition or a validated person parameter.

58 × 60 × 288 gives **1,002,240 nominal rows per calendar (0.755% of train.parquet)**
for the fast-route common numerical survivors. This is earlier-stage qualification
than V3's 56 survivors after a third calendar (967,680 nominal rows). The new arm
has not had its own stress/third-calendar test or a forecasting-utility test;
the count is not a useful-data increase. The sensor arm's 62 numerical survivors
also do not justify adoption. No pretraining or large corpus generation started.

## Reproduction and evidence

```powershell
uv run --no-sync --with numba python -m synthetic.hovorka_hybrid.observation
uv run --no-sync --with numba python -m synthetic.hovorka_hybrid.observation --fast-route --output data/output/hovorka_hybrid_v6_fast_route
```

Run artifacts: `data/output/hovorka_hybrid_v6_observation/` and
`data/output/hovorka_hybrid_v6_fast_route/`. They preserve source snapshots,
provenance hashes, calibration curves, scored latent glucose/noise arrays and
full audit parquets. Completed output folders cannot be overwritten.
Frozen [sensor results](OBSERVATION_RESULTS.json),
[fast-route results](FAST_ROUTE_RESULTS.json), and
[shape/provenance-related diagnostics](OBSERVATION_DIAGNOSTICS.json) accompany
this report. The same reused 64-person development reference is not a final
holdout. Source data and earlier results remain unchanged.

**35 focused tests passed**, including new tests of finite/time-correct increment
statistics, exact recovery of standardized noise innovations, causal prefix
consistency, synthetic decomposition recovery and exclusion of diagnostic lags
from fitting. Existing tests verify the upstream mixed-route equivalence and
carbohydrate mass conservation. Both experimental runs independently replay the
original V3 calendars exactly.
