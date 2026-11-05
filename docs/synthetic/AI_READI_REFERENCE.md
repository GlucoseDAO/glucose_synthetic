# AI-ready multi-group glucose realism reference

Profiled on 2026-10-27 from
`data/input/metabonet/ai_ready_full4.csv`. The source file is unchanged.
Exact statistics, quality counts, hourly profiles and provenance are saved in
[AI_READI_REFERENCE.json](AI_READI_REFERENCE.json).

## Role alongside the primary T1 reference

This is a useful **additional, group-specific reference for glucose realism and
possible auxiliary pretraining**. Keep confirmed T1 data from MetaboNet as the
primary target. Do not replace its reference distribution with a pooled mixture
from this file.

**There is no explicit T1 diagnosis label in this CSV.** The four raw labels are
listed below. The existing repository normalizer maps `insulin_dependent` to
`Insulin-T2DM`, not `T1DM` ([mapping](../../src/common/data/loading.py)). That is
an existing project convention, not an independently verified diagnosis from
this CSV. Until a source data dictionary or participant diagnosis mapping
confirms otherwise, report this group as **insulin-dependent, diagnosis not
independently verified**; never silently relabel it as T1. Filename and glucose
variability cannot establish diagnosis.

User clarification on 2026-10-27: the diagnosis is unknown to the user and is
probably T2. Working interpretation: **likely insulin-treated T2, unconfirmed**.
This is contextual evidence, not a verified diagnosis. Keep the raw label in
data and exclude this group from confirmed-T1 reference statistics; use it only
as a separately labeled auxiliary reference unless better metadata arrives.

## Inventory and recording structure

The file contains **6,027,765 rows, 21 columns, 2,232 people and 3,201 sequences**,
occupying 846,174,768 bytes. Ages range from 40 to 94. It is therefore an older
adult reference, not evidence for pediatric realism.

| Raw Study Group | Short label used below | People: train / val / test | All rows | Train people eligible for glucose bands |
|---|---|---:|---:|---:|
| `healthy` | Healthy | 587 / 86 / 86 | 2,072,688 | 587 |
| `pre_diabetes_lifestyle_controlled` | Prediabetes/lifestyle | 375 / 87 / 87 | 1,515,841 | 375 |
| `oral_medication_and_or_non_insulin_injectable_medication_controlled` | Medication-controlled | 479 / 108 / 90 | 1,818,059 | 478 |
| `insulin_dependent` | Insulin-dependent | 103 / 62 / 82 | 621,177 | 103 |

The recommended splits contain 1,544 / 343 / 345 people and
4,195,399 / 910,133 / 922,233 rows. No person crosses recommended splits or
study-group labels. No duplicate person/timestamp keys, timestamp parse
failures, sequence ownership conflicts or within-person age conflicts were
found. Treat a person as `ai_ready:<User ID>`; `sequence_id` identifies a segment,
not a new independent person. Do not equate numeric IDs across data sources.

All timestamps fall on a five-minute grid; all 6,024,564 within-sequence
intervals are exactly 300 seconds. Segment boundaries can contain gaps and are
not bridged for step or hourly-correlation statistics. The median person's
elapsed record is approximately **9.9 days** in each group. Across all sequences,
the median span is 8.24 days and p90 is 9.92 days. These are short recordings,
even though the total file contains millions of rows.

## Observation policy and data quality

The primary mask is **`Glucose Observed == 1` AND finite positive glucose**.
Never interpolate glucose for these reference statistics. Under this rule,
6,026,309 readings are retained: **99.976% of rows**. All rows have a finite
glucose value, so using non-null values alone would incorrectly include 1,456
unobserved/unknown-status readings: 1,319 flag-zero and 137 flag-null rows.

`Event Type == Interpolated` is not equivalent to missing glucose. There are
292,433 such rows, of which **290,977 still have glucose flag one**. This is
consistent with row-level processing of other channels, but original acquisition
provenance was not independently audited. The profile therefore also records a
conservative sensitivity check excluding every `Interpolated` row. In train,
the median person-level change in mean glucose is +0.075 to +0.090 mg/dL across
groups; median CV changes are about zero (largest +0.0046 percentage points).
Those two summaries are insensitive to this choice; that does not validate the
provenance of every sample or every temporal feature.

Retained glucose ranges from 39 to 400 mg/dL: 134 readings equal 40, 112 equal
400, and one is below 40. These endpoints may reflect recording/device limits;
do not interpret them as established physiological bounds or automatically
delete the 39 mg/dL observation.

| Channel | Finite and observation-flag-one share of all rows | Important distinction |
|---|---:|---|
| Glucose | 99.98% | Primary glucose reference |
| Heart rate | 76.03% | 600,056 additional finite values lack flag one |
| Steps | 87.71% | Interval/cumulative semantics need a data dictionary |
| Active calories | 21.30% | Sparse relative to other wearable fields |
| Stress | 69.28% | Device-derived scale/meaning not verified |
| Respiratory rate | 73.24% | 768,272 additional finite values lack flag one |
| Oxygen saturation | 9.73% | About 3.33 million finite values lack flag one; another 1,045 flag-one values are non-finite |

Presence of a wearable value is not proof that it was observed. Wearable
coverage is much better than in the previously audited T1 file, making this a
possible source of activity-proxy checks. It does not supply measured VO2,
exercise interventions, or validated activity effects in T1.

There are **no basal, bolus, carbohydrate or meal-event columns**. Total daily
insulin, basal share, bolus frequency, carbohydrate intake and meal-aligned
glucose rise are unavailable, not zero. Missing medication/treatment details
also prevent direct treatment-conditioned physiological fitting from this CSV.

## Train-only reference parameters

Each cell is **p10 / median / p90 across people**, with equal person weight.
These are descriptive empirical bands, not clinical reference ranges or fitted
physiological parameter priors. All percentages are 0–100; changes in percentages
are percentage points. Person-level glucose statistics require at least 288
observed readings, giving **1,543 eligible train people**. The one excluded
train person is in the medication-controlled group.

| Metric | Healthy | Prediabetes/lifestyle | Medication-controlled | Insulin-dependent |
|---|---|---|---|---|
| Mean glucose, mg/dL | 102.04 / 115.53 / 135.05 | 105.67 / 123.80 / 148.94 | 110.65 / 138.95 / 191.05 | 117.28 / 159.48 / 240.87 |
| Glucose CV, % | 13.27 / 16.65 / 21.83 | 13.39 / 17.53 / 23.20 | 14.61 / 20.25 / 27.30 | 16.91 / 25.76 / 32.77 |
| Time 70–180, % | 92.25 / 98.47 / 99.75 | 84.56 / 97.72 / 99.73 | 45.82 / 89.49 / 99.06 | 18.39 / 72.86 / 96.74 |
| Time below 70, % | 0.00 / 0.14 / 1.59 | 0.00 / 0.04 / 1.08 | 0.00 / 0.00 / 1.11 | 0.00 / 0.11 / 2.32 |
| Time below 54, % | 0.00 / 0.00 / 0.21 | 0.00 / 0.00 / 0.18 | 0.00 / 0.00 / 0.15 | 0.00 / 0.00 / 0.32 |
| Time above 180, % | 0.00 / 0.74 / 6.94 | 0.04 / 1.75 / 15.37 | 0.28 / 10.04 / 54.18 | 2.27 / 27.07 / 81.61 |
| Time above 250, % | 0.00 / 0.00 / 0.15 | 0.00 / 0.00 / 0.71 | 0.00 / 0.21 / 9.73 | 0.00 / 2.77 / 44.88 |
| Mean absolute 5-minute change, mg/dL | 2.38 / 3.07 / 3.93 | 2.44 / 3.06 / 4.06 | 2.62 / 3.35 / 4.28 | 2.91 / 3.66 / 5.05 |
| 1-hour autocorrelation | 0.22 / 0.40 / 0.58 | 0.25 / 0.43 / 0.61 | 0.29 / 0.53 / 0.74 | 0.38 / 0.72 / 0.85 |
| Within-person daily-mean SD, mg/dL | 3.67 / 6.09 / 9.81 | 3.79 / 6.44 / 11.49 | 4.58 / 8.97 / 17.71 | 6.63 / 15.36 / 31.30 |
| Daily-mean lag-1 correlation | −0.30 / 0.23 / 0.72 | −0.28 / 0.27 / 0.69 | −0.40 / 0.17 / 0.68 | −0.46 / 0.15 / 0.58 |

Between-person SD of whole-record mean glucose is 17.23, 19.29, 36.17 and
48.37 mg/dL respectively. This is distinct from the within-person daily-mean SD
in the table. In particular, high population spread in the insulin-dependent
group must not be mistaken for high variation within every person.

Daily means require at least **231 observed readings per calendar day** (80% of
288). Within-person daily-mean SD uses sample SD over at least three qualified
days; its train denominators are 584 / 375 / 473 / 98 people. Daily lag uses only
adjacent qualified calendar dates and requires at least three adjacent pairs;
denominators are 576 / 373 / 466 / 96. There are 19,564 qualified days across the
whole file. With roughly ten days per person, lag estimates are noisy and do
not establish week-to-month physiology. Timestamps have no timezone metadata;
24-hour profiles use their supplied clock and cannot establish circadian phase
relative to UTC or sleep.

The JSON also includes p1, p5, p25, p75, p95, p99, IQR, per-metric denominators,
glucose p05/p95 distributions, observation duration, age, and 24 hourly bands of
person-level mean glucose. `references.train` is for development calibration;
`references.all_descriptive` combines recommended splits for description only.
This report has inspected aggregate full-file distributions, so it does not
establish an untouched final audit cohort.

## How to use this reference

1. **Keep T1 primary and labels separate.** Use the existing confirmed-T1
   MetaboNet reference for T1 simulations. Use this file's four group-specific
   train references for matching auxiliary simulated groups. An insulin-dependent
   profile cannot qualify a T1 generator by substitution.
2. **Compare like recording lengths and masks.** Compare approximately ten-day
   synthetic segments with observed five-minute CGM, matching age and recording
   conditions where possible. Use exact-time within-sequence step/hour pairs;
   do not bridge missing intervals or fill CGM. Preserve the daily coverage and
   person eligibility rules used here.
3. **Use a glucose-only smoke screen.** Six existing gate metrics are available:
   mean glucose, CV, time 70–180, time below 70, time above 250 and mean absolute
   step. Test those against the selected group's p10–p90 bands, and report the
   unavailable treatment/meal metrics explicitly. Do not call this a full 9/9
   pass. Then check distribution spread, tails, hourly shape, persistence and
   joint feature relationships. Marginal bands alone do not validate a generator.
4. **Respect the short horizon.** Use this reference for short-window realism,
   daily variability and group coverage. Keep the longer T1 records for
   multi-week/month drift, seasonal behavior and long-run capacity. Millions of
   short-record rows do not establish a long within-person horizon.
5. **Test auxiliary pretraining rather than assume benefit.** Preserve the
   recommended person splits; use train participants only for pretraining and
   fitting reference bands. Keep T1-held-out forecasting and its critical slices
   as the selection target, with matched training-update controls. Do not choose
   group weights by pooling everything into an easier glucose distribution.
   Missing insulin/carbohydrate channels must remain explicitly unavailable,
   rather than teaching the model that unrecorded treatment equals zero. A
   glucose-only pretraining arm is a clean option when channel masking is absent.
6. **Require appropriate physiology for auxiliary simulations.** Healthy and
   non-insulin-treated groups need endogenous insulin regulation and treatment
   mechanisms appropriate to them. Moving the mean of a T1 body downward does
   not establish healthy physiology. Existing healthy E-DES work is only an
   isolated absorption probe, not a ready multi-group generator.

No training mixture, simulator parameters or existing realism gates were changed
by this profiling task. Historical W41 exclusion of AI-READI remains historical;
using it in a new experiment requires a separately recorded arm and provenance.

## Reproduction and verification

Run from the repository root with the existing environment:

```powershell
.venv\Scripts\python.exe -X utf8 -m synthetic.ai_readi_reference
.venv\Scripts\python.exe -X utf8 -m pytest tests/test_ai_readi_reference.py -q
```

The [profiler](../../src/synthetic/ai_readi_reference.py) saves strict JSON and a
SHA-256 source fingerprint. It exports aggregate statistics, not participant
records. Three focused tests passed, covering temporal gaps/sequence cuts,
missing readings, daily adjacency and equal-person bands. An independent Polars
aggregation reproduced all four train-group eligible-person counts and median
mean-glucose/CV values to 1e-9. Group/split row counts reconcile to the full file.
The test run emitted a pytest cache write-permission warning; the tests passed.
