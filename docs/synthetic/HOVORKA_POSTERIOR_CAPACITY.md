# Joint-posterior Hovorka pilot: 2026-10-27

**Decision: no-go for bulk generation.** The next primary-route prototype in the
capacity plan has been implemented and run: an extended Hovorka body with a
joint, real-data-conditioned approximate population and correlated daily
sensitivity/action-time variation. This particular approximation failed both
realism and long-run physiological qualification. It does not support a
`train.parquet`-sized useful corpus. This result concerns the implemented finite
particle approximation, not a falsification of Cambridge Bayesian e-cloning or
of the Hovorka family.

## Implementation and frozen experiment

The implementation is [posterior.py](../../src/synthetic/py_mgipsim/posterior.py),
with [method and commands](../packages/synthetic/py_mgipsim/POSTERIOR.md).
It calls an external GPL-3.0 py-mgipsim checkout at commit
`b985f8c2ea385d1b2b8480957b730866e07772f1`; upstream model code was not vendored.
The new compiled one-minute RK4 loop matched the existing independent probe on
a meal-plus-insulin scenario with maximum difference **1.14e-13 mg/dL**.

Four parameters are sampled and conditioned jointly: insulin sensitivity,
insulin absorption time, meal absorption time, and endogenous production.
The prior samples intact bundled bodies plus four log multipliers; it does
not independently resample every physiological constant. Finite ABC importance
weights condition these draws on six clinical summaries. This is a tractable
approximation, **not a converged MCMC posterior**.

The real file was checked directly: **132,772,529 rows, 37 columns**. Identity
uses `source_file:id`, so equal raw IDs in different studies are not merged.
Among 257 people with treatment-complete records, 85 met the 60-day glucose
coverage criteria. The frozen pilot selected **16 calibration and 64 different
audit people**, each for 60 days. Windows require at least 80% observed CGM and
200 readings per day. Missing glucose is retained; basal is forward-filled
causally. This is a cleaner pump-data subset, not an audit of every real cohort.

For each calibration person, 32 prior particles were simulated against recorded
treatment inputs. Week 1 warms hidden compartments; week 2 fits the summaries;
weeks 3–4 test conditional predictions without glucose assimilation. The
remaining people do not enter fitting. Five hundred posterior draws face
matched fasting, meal and insulin challenges. Eighty sampled people then run
two independent 60-day event calendars: **2,764,800 generated rows**.

Generation uses new meal calendars and a simple open-loop policy, with clinical
meal/insulin budgets sampled jointly with physiological particles. It never
replays real glucose. The daily latent SDs/covariance and CGM error process are
fixed hypotheses, not inferred longitudinal physiology. The generated parquets
use the existing CGM/basal/bolus/carbs contract. No forecasting model receives
future scheduled events.

## Inference and physiology

Only **47 of 512 prior particles** passed the calibration numerical and summary
checks. **Six of 16 calibration people had no valid particles**. Among the ten
remaining people the median effective sample size was **1.0 of 32**; even the
largest was only 2.3. The 80 generated people selected just **13 unique posterior
particles**. This is a severe inference/population-support warning, not 80
independently qualified physiological identities. Failed calibration people are
reported explicitly; the subsequent generator is biased toward those that fit.

The short challenge accepted **440/500 (88%)** against its proposed 80% threshold.
This only checks numerical behavior and meal/insulin response signs; it does not
establish recovery, clinical matching, or output-space population packing.

Long runs failed much more strongly: only **5/80** people passed numerical
qualification in calendar 1 and **4/80** in calendar 2. The CGM device range clipped
**48.1% and 50.7%** of samples. Median upstream Q1 hard-repair fractions were
**30.8% and 33.7%** of RK-stage evaluations; the intended allowance is 0.1%.
These failures preclude crediting the output as physiological variation.

Conditional weeks 3–4 also showed poor transfer: only 10% of fitted people had
real mean glucose inside the eight-particle 5th–95th predictive envelope, and
none had time in range covered. These small-particle envelopes are diagnostic,
not calibrated Bayesian credible intervals.

## Held-out-person realism and variability

The broad median-in-real-p10–p90 gate passed **2 of 9** metrics: carbohydrate/day
and total daily insulin. The other seven failed.

| Measure | Real audit median | Synthetic median |
|---|---:|---:|
| Mean glucose, mg/dL | 154.8 | 201.3 |
| Glucose CV, % | 34.5 | 61.2 |
| Time 70–180, % | 66.5 | 17.8 |
| Time below 70, % | 2.4 | 25.8 |
| Time above 250, % | 7.6 | 37.0 |
| Absolute five-minute change, mg/dL | 3.8 | 1.9 |
| Meal rise, mg/dL | 41.0 | 9.9 |
| Carbohydrate/day, g | 135.3 | 115.1 |
| Insulin/day, U | 37.3 | 27.2 |

The low five-minute change is not a smoothness success: extensive clipping and
long extreme plateaus coexist with excessive variation across days.

| Hierarchy measure | Real audit | Synthetic |
|---|---:|---:|
| Between-person SD of daily mean glucose, mg/dL | 25.6 | 85.1 |
| Median within-person daily-mean SD, mg/dL | 21.1 | 106.3 |
| Within-person SD of daily time above 250, percentage points | 8.46 | 38.93 |
| Daily-mean lag-1 correlation | 0.225 | 0.775 |
| Fortnight-mean SD / daily-mean SD | 0.351 | 0.560 |

A three-feature daily-summary classifier, with entire people held out of each
fit, distinguished real from synthetic days with **AUC 0.951**. Even this small
representation separates the cohorts easily. Raw-window/JEPA coverage was not
promoted after this failure.

There were **26,687/141,600 within-person day pairs** below 5 mg/dL glucose RMSE,
including exact duplicate days from clipped plateaus. Second calendars cleared
the original simple 1.25 separation rule in 18/80 cells; its median ratio was
0.556. **That original comparison used 60 days versus 60 days but a 10-day versus
10-day sampling floor, so the ratio is biased by unequal sample sizes.** A later
matched-size reanalysis using six independent 10-day comparisons per person
gave a median ratio of 1.278 and 42/80 cells at or above 1.25
([raw results](HOVORKA_MATCHED_CALENDARS.json)). This is an exploratory estimate
without confidence bounds. None is credited as an additional user because
physiological qualification already failed and the output-packing gate was not
passed. A rerun of the earlier stock py-mgipsim probe with matched samples gave
9/20 above the point threshold rather than the originally reported 1/20; no
additional identities are qualified without confidence bounds and realism
([corrected result](PY_MGIPSIM_FREE_LIVING_MATCHED.json)).

Prefix-to-tail ratios were 4.12, 3.37, 2.57, 2.07 and 1.66 at 7, 14, 21, 30 and
45 days. The repository saturation test did not reach its floor. **This is not
evidence of useful long-horizon novelty**: unrealistic slow excursions and solver
repairs can keep distributions apart. No useful-day horizon is credited.

## Capacity and potential

### Fixed drift-off ablation

After the failed primary result, a diagnostic run reused the **same posterior,
people, event schedule, doses, sensor and seed**, setting daily sensitivity and
action-time deviations to zero. It did not refit parameters or replace the
primary result.

| Check | Primary daily drift | Drift off | Real audit |
|---|---:|---:|---:|
| Numerical acceptance, people | 5/80 | 63/80 | — |
| Realism metrics inside band | 2/9 | 4/9 | — |
| Sensor clipping, % | 48.1 | 13.8 | — |
| Within-person daily-mean SD, mg/dL | 106.3 | 19.4 | 21.1 |
| Between-person mean SD, mg/dL | 85.1 | 80.8 | 25.6 |
| Daily-mean lag-1 correlation | 0.775 | 0.245 | 0.225 |
| Group-held-out day-summary C2ST AUC | 0.951 | 0.900 | — |

The assumed daily drift is responsible for much of the long-run instability
and excess within-person variation. Turning it off largely repairs those two
properties, but does **not** repair population realism: between-person variation
remains far too large, 5/9 smoke metrics still fail, and even a small classifier
distinguishes the cohorts easily. Therefore this is not simply a drift-amplitude
tuning problem. Joint inference/policy confounding remains a separate failure.

Run the ablation with:

```text
uv run --no-sync --with numba python -m synthetic.py_mgipsim.posterior_diagnostics --run data/output/hovorka_posterior_v1
```

### Train-size interpretation

**Current prototype: no supported useful capacity at train size.** At a
hypothetical 30 useful days, raw parity requires **15,368 qualified users**;
at 60 days it requires **7,684**. This experiment qualified neither that number
of observable response classes nor a useful longitudinal horizon. Its 2.76M
written rows are attempted output, not demonstrated useful information.

The architecture retains research potential because its physiology, posterior,
policy, sensor and drift components can be tested separately. This run shows
that adding an approximate posterior and arbitrary correlated drift is
insufficient. The next scientific work is a better-covered joint inference
scheme over demonstrably identifiable axes, treatment/hidden-meal/controller
modeling, and longitudinal posterior predictive validation. A new scalar
realism tuning sweep or more calendar seeds would not resolve these failures.

Forecast pretraining was not run: the plan requires realism first. Consequently
this experiment establishes neither improved forecasting nor useful augmentation
of rare events. Bulk generation should remain stopped.

Raw frozen results: [HOVORKA_POSTERIOR_CAPACITY.json](HOVORKA_POSTERIOR_CAPACITY.json).
The full local artifacts, exact split and two calendars are under
`data/output/hovorka_posterior_v1/` and
`data/cache/hovorka_posterior_real_v1.{json,parquet}`. Eight focused tests pass,
including split identity, missing-CGM preservation, sparse meal budgets,
importance-sampling failure handling, joint transforms and latent stationarity.
