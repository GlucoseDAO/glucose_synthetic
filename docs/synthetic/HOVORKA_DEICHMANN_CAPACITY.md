# Hovorka-Deichmann capacity screen

## Decision

The experimental
[`dtu-mt-patient-generator`](https://github.com/federicomarra/dtu-mt-patient-generator)
is a useful engineering scaffold, but its current population is not qualified
for a `data/input/metabonet/train.parquet`-sized corpus. It can be updated toward
the requirement, but the necessary work is a fitted population model and
external validation. Adjusting parameter ranges and realism knobs is
insufficient.

This is the second tested candidate after py-mgipsim. It implements an
18-state Hovorka-Deichmann system: ten Hovorka glucose/insulin states and eight
exercise states, plus Monte Carlo patient sampling, meal and exercise overlays,
dawn effects, sensor error, safety actions, and candidate rejection.

The evaluated upstream commit was
`f8dd6820b31523da115779b057e6da46331c2be5`. Its README contains an MIT license
notice, but the checkout has no separate `LICENSE` file. More importantly, its
own limitations document states that it has not been validated against real
type-1-diabetes data. Aerobic parameters derive from five paediatric patients;
anaerobic behavior and the multi-day exercise-state cap are explicitly
experimental.

## Out-of-box experiment

The bounded probe generated two independent cohorts of six accepted patients
for 14 days, producing 48,384 five-minute rows in 469 seconds. Defaults were
preserved. A separate parameter-only audit sampled 500 Monte Carlo candidates.

Acceptance varied materially by seed:

- seed 7 accepted 6 of 8 sampled candidates; one candidate was unstable and one
  failed hyperglycaemia limits;
- seed 29 accepted 6 of 13; seven failed hyperglycaemia limits.

The current rejection yield was therefore 75% in one small cohort and 46% in
the other. This is too uncertain to establish the documented 80% acceptance
gate, and rejection can select away clinically relevant poor-control tails.

The out-of-box cohort failed six of nine broad realism metrics:

- mean glucose was 179.0 mg/dL, above the real 123.2–176.6 band;
- coefficient of variation was 29.7%, below the real 30.2–43.0 band;
- time in range was 51.6%, below the real 56.9–84.8 band;
- mean absolute five-minute change was 12.84 mg/dL, over twice the real upper
  bound of 5.44;
- carbohydrates were 262.9 g/day, above the real upper bound of 184.9;
- median meal rise was 113.7 mg/dL, above the real upper bound of 63.

Time below 70, time above 250, and total daily insulin passed the broad median
gate. Passing three marginal checks does not offset six failures.

## Variability and capacity

Within-person daily-mean spread was close to real in this small sample:
21.22 mg/dL versus 20.91 real. Other hierarchy measures did not jointly match:

- between-person daily-mean spread was only 62.5% of real;
- within-person time-above-250 spread was 126% of real;
- daily-mean lag-1 was 0.201 versus 0.280 real.

The day-summary distance reached the same-sample floor quickly: ratios were
1.35 at three days, 0.71 at seven, and 0.48 at ten. Fourteen days is too short
to estimate the project's 30-day working horizon, so no useful-day capacity is
credited from this run. The early curve is a warning that randomized daily
overlays may fill their support within about a week.

There were no near-literal repeated days in the first cohort: the closest daily
glucose RMSE was 25.8 mg/dL. This does not establish continuing information
growth. Independent patient/calendar cohorts were separated by 2.42 times the
first cohort's sampling floor, showing that new Monte Carlo draws can move the
cohort distribution. A same-body second-calendar test was not available, so
calendar seeds cannot be counted as new users.

The 500 nominal prior draws varied 25 numerical parameters. Their standardized
parameter participation ratio was 23.8, with 22 components explaining 90% of
parameter variance. This is broader than the fixed py-mgipsim population, but
it is not demonstrated physiological capacity. Most priors are sampled
independently from literature ranges and have not been fitted as a joint
posterior to this project's real population. Output-space equivalence,
parameter compensation, rejection selection, and controller feedback can
collapse nominal dimensions.

## Can tuning rescue it?

Two post-hoc engineering repair attempts tested whether the largest marginal
misses were configurable. Both scaled meal carbohydrate to 65%, lowered the
calibration target from 7.5 to 6.5 mmol/L, and increased sensor-noise
autocorrelation from 0.70 to 0.95.

With the original 0.33 mmol/L sensor-noise SD, eight of nine medians entered the
real bands. Mean absolute five-minute change still failed at 8.51 mg/dL.

Reducing sensor-noise SD to 0.15 mmol/L moved five-minute change to
4.14 mg/dL and retained passing mean glucose, time in range, carbohydrates,
insulin, meal-rise, and tail medians. Coefficient of variation then fell to
28.8%, below the real lower bound of 30.2%. The two settings expose a trade-off:
observation noise can supply pooled variability or realistic point-to-point
smoothness, but this simple sensor process did not supply both.

The tuning result shows that several marginal failures are configurable. It
does not establish quality:

- both attempts were tuned after reading the initial realism table;
- each used only six accepted patients and 14 days;
- the nine-metric gate ignores tails, covariance, event responses, hierarchy,
  coverage, rejection bias, and forecast utility;
- between-person spread remained low, day-level autocorrelation weakened, and
  time-above-250 day-to-day spread fell to about half of real in the second
  attempt.

Further scalar tuning to force a smoke-gate pass would not answer the population
or capacity question.

## Potential after substantive updates

The architecture has useful properties for a research prototype: arbitrary
patient generation, explicit rejection diagnostics, editable Python
parameters, exercise states, event labels, and distinct behavior and sensor
layers. These make a scientifically stronger version feasible.

The minimum credible update is:

1. Fit a joint posterior over a small identifiable Hovorka parameter set using
   calibration-only real people; preserve parameter covariance.
2. Replace fixed-patient physiology with correlated daily insulin-sensitivity
   and action-time states informed by longitudinal data.
3. Revalidate aerobic exercise in adults and quarantine anaerobic and
   multi-day exercise-cap behavior until event-response checks pass.
4. Fit therapy, meal, sensor, and missingness processes separately from the
   physiological posterior.
5. Generate at least 500 candidates, require at least 80% acceptance without
   broad clipping, and cluster accepted candidates by observable challenge
   responses above a same-body calendar/noise floor.
6. Run a 60-day held-out distribution audit, a 365-day saturation test, and the
   scratch-forecaster utility experiment before scaling.

These changes are possible within this modular codebase, but they constitute a
new calibrated virtual-population study. They are not ordinary parameter
tweaks.

## Train-size prediction

At a hypothetical 30 useful days, 15,368 independently qualified users are
required for 132,772,529 five-minute rows. This probe established no qualified
user count and no 30-day horizon. The current single-process throughput projects
to about 14.9 days merely to compute the target raw rows, before full audits or
training.

The implementation can mechanically sample parameters and produce a file of
the requested size. It cannot currently justify those draws as realistic,
non-repetitive people. **Current model: no-go. Updated architecture:
scientifically plausible but unproven, conditional on posterior fitting,
external validation, measured output-space capacity, and forecast utility.**

Raw results:

- `docs/synthetic/HOVORKA_DEICHMANN_CAPACITY.json`
- `docs/synthetic/HOVORKA_DEICHMANN_TUNING.json`
- `docs/synthetic/HOVORKA_DEICHMANN_TUNING_V2.json`
