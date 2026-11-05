# Hovorka V5: controlled meal-process experiments

Date: 2026-10-29. This checkpoint isolates the meal-process changes that were
bundled in V4. **V3 remains the reference model; no useful-row expansion is
claimed from these mechanism tests.**

## What is controlled

The first experiment keeps exactly the 80 V3 selected body/profile pairings,
their response parameters, treatment policies, physical food budgets for each
day, logging probabilities and complete sensor-noise arrays. It uses the same
two 60-day calendars after seven burn-in days. All configurations are reported;
there is no audit-based replacement, resampling or clinical reweighting.

Three arms are implemented in `ablation.py`:

1. **Baseline:** reproduces V3. All CGM, carbohydrates, basal and bolus values in
   both saved calendars match the original files to 1e-10 absolute tolerance.
2. **Timing:** replaces the clock times of the three daily meals using the
   calibration-only hourly intensity. Meal masses, logging decisions, planned
   dose amounts and dose delays stay fixed; doses beyond the horizon are omitted.
3. **Meal structure:** samples empirical meal counts, timing and relative sizes,
   retaining each original daily food total and V3's dose-error/missing-dose and
   logging laws. This is a count/partition/timing bundle, not a pure count test.

The physical and perceived carbohydrate quantities remain equal, as in V3.
No new intake prior, unit conversion, mixed gut route, physiological drift or
sensor variance is introduced. Random streams are local to each record/day;
changing the event count does not perturb later days' random draws. Inputs
are generated from calibration parameters and random draws, never future CGM.

## Fixed-parameter results

| Measure | V3 control | Timing only | Meal structure | Real T1 |
|---|---:|---:|---:|---:|
| Broad realism checks, calendars 1 / 2 | 8/9 / 8/9 | 8/9 / 7/9 | 7/9 / 7/9 | — |
| Numerical survivors, calendars 1 / 2 | 67 / 66 | 62 / 56 | 56 / 51 | — |
| Survivors common to both calendars | 61 | 50 | 43 | — |
| Originating clinical profiles among common survivors | 16 | 15 | 16 | — |
| Within-person daily-mean SD, mg/dL | 18.31 / 18.52 | 19.48 / 19.53 | 19.81 / 19.34 | 21.14 |
| Between-person daily-mean SD, mg/dL | 26.29 / 26.48 | 25.65 / 25.86 | 25.30 / 26.13 | 25.55 |
| Within-person daily TAR>250 SD, points | 7.05 / 6.84 | 7.44 / 6.94 | 6.84 / 6.72 | 8.46 |
| Five-minute absolute CGM step, mg/dL | 2.814 / 2.868 | 2.780 / 2.821 | 2.719 / 2.746 | Median 3.827; p10 2.878 |
| Parent-clinical-profile grouped classifier AUC | 0.701 | 0.687 | 0.710 | Ideally near 0.5 |
| Shape precision proxy | 0.656 | 0.750 | 0.641 | Exploratory |
| Shape coverage proxy | 0.641 | 0.609 | 0.594 | Exploratory |

Timing alone brings daily variation to about 92% of real and population spread
to 100–101% in these calendars. This is a candidate mechanism-level finding,
not a demonstrated general improvement. A paired bootstrap resampling the 16
originating clinical profiles (keeping related configurations and both calendars
together) gives a timing difference interval of -0.64 to +1.46 mg/dL for the
median per-configuration within-person SD; it includes no gain. This describes
uncertainty across these synthetic configurations, not uncertainty in a real
population. Timing does not repair
five-minute movement; timing's second calendar also underproduces time below
70 mg/dL. Changing counts and meal partitioning makes the movement gap larger.
The fixed-parameter numerical survivor count falls in both arms.

Day shapes are compared with the same 32 synthetic configurations, 32 real
people, four complete days each and the same sampling seed. Three disjoint-real
splits provide a matched real/real distance floor. The timing arm's improved
precision but reduced coverage repeats V4's tradeoff. The encoder standardizes
glucose level/scale, saw overlapping source families, and these are global-radius
exploratory proxies without uncertainty bounds. They do not measure useful rows
or forecasting benefit. Classifier and window diagnostics use calendar 1.

## Calibration-only timing response refit

The fixed-parameter challenge does not establish that timing cannot work: V3
response parameters were fitted to V3 meal clocks. A bounded follow-up refits
the original 36-point peripheral/insulin/gut-time grid for the same 80 proposals
using the original two calibration seeds and original objective. It retains
the same food, dose, sensor and controller assumptions, hard feasibility on both
14-day calibration calendars, and equal clinical-profile selection quotas.
The reused 64-person development reference never enters fitting. The decision
to run this follow-up follows development-audit inspection; it is not final
holdout validation.

Of 80 proposals, 78 have a feasible refit. Equal clinical quotas select **64**
(four per profile). The same separate two-day large-meal/delayed-dose stress
challenge passes all 64. The 60-day results are:

| Measure | Timing refit, 64 records | Real T1 |
|---|---:|---:|
| Broad realism checks, calendars 1 / 2 | 8/9 / 7/9 | — |
| Numerical survivors, calendars 1 / 2 | 53 / 50 | — |
| Common numerical and stress survivors | **45**, covering all 16 clinical profiles | — |
| Within-person daily-mean SD, mg/dL | 19.78 / 19.05 | 21.14 |
| Between-person daily-mean SD, mg/dL | 24.63 / 25.22 | 25.55 |
| Within-person daily TAR>250 SD, points | 6.30 / 6.08 | 8.46 |
| Daily-mean lag 1 | 0.233 / 0.226 | 0.225 |
| Parent-profile grouped classifier AUC | 0.716 | Ideally near 0.5 |
| Shape precision / coverage proxies | 0.750 / **0.563** | Exploratory |

Five-minute movement still fails both calendars. Time below 70 mg/dL narrowly
misses the second calendar's broad reference band: 0.336% versus a real p10
of 0.343%. That small boundary miss should not be overstated; the larger
remaining problems are movement, tail variability, shape coverage and numerical
survival. These measures are computed on the attempted pool, rather than hiding
poor configurations by computing realism only on survivors.

To separate response refitting from pool selection, we also restrict both old
arms to exactly the refit's 64 pairings:

| Same 64 pairings | V3 baseline | Timing, V3 parameters | Timing, refitted parameters |
|---|---:|---:|---:|
| Common numerical survivors | **48** | 40 | 45 |
| Broad checks, calendars 1 / 2 | **8/9 / 8/9** | 8/9 / 7/9 | 8/9 / 7/9 |
| Within-person daily-mean SD | 19.43 / 19.11 | 19.90 / 20.71 | 19.78 / 19.05 |

Refitting therefore recovers some lost stability, but does not beat the old
model on matched pairings. The refit's apparent daily-variability gain versus
the full 80-record baseline is partly a selection effect. This comparison is
conditional on a calibration-selected subset; it is not a new population trial.

## Decision and useful-data size

**Do not promote V5 or expand its calibration grid.** Preserve V3 and retain
empirical timing as an interpretable part for later combinations. Independent
hourly intensity does not enforce a person's meal-to-meal routine, and sparse
diaries do not identify actual meal counts. These assumptions may explain why
sampling more meal patterns does not expand realistic coverage, but this
experiment cannot uniquely identify the cause.

The 45 refit survivors imply **777,600 nominal rows per 60-day calendar**,
**0.586%** of `train.parquet` (132,772,529 rows). They have not had a third
prospective calendar or forecasting-utility test. V3's 56 survivors after its
third calendar imply 967,680 nominal rows, also not a validated useful corpus.
The fixed-pool timing and structure arms imply 864,000 and 743,040 rows
respectively before a separate stress/prospective qualification. These counts
do not justify a larger useful-data claim or multiplying capacity by calendar
count. No forecasting training or large generation run was started.

The next investigation should distinguish the sensor observation process from
within-day physiology: estimate short-lag residual structure on calibration
records and compare clean simulated glucose with observed CGM at several time
scales. Do not increase noise simply to cross the movement threshold. A sensor
change should reproduce multi-lag statistics and leave insulin/meal response
tests intact; physiological changes need their own controlled response checks.
Meal timing alone has now been tested sufficiently for this stage.

## Reproduction and interpretation

```powershell
uv run --no-sync --with numba python -m synthetic.hovorka_hybrid.ablation
uv run --no-sync --with numba python -m synthetic.hovorka_hybrid.refit_timing
```

Completed output directories cannot be overwritten. Artifacts are under
`data/output/hovorka_hybrid_v5_ablation/` and
`data/output/hovorka_hybrid_v5_timing_refit/`. The fixed-pool comparison separates
effects of the meal process from clinical selection; a refitted/selected pool
must be interpreted separately. Neither two calendars nor absence of duplicate
days proves a longer useful stay or additional independent body types.

Frozen evidence: [fixed-pool results](MEAL_ABLATION_RESULTS.json),
[window and bootstrap diagnostics](MEAL_ABLATION_DIAGNOSTICS.json),
[timing refit](TIMING_REFIT_RESULTS.json), and
[refit diagnostics and matched controls](TIMING_REFIT_DIAGNOSTICS.json).
Source snapshots and protocols are retained in the run folders. Original V3/V4
results and real data are unchanged.

Validation: **32 focused tests passed**, including three new checks of preserved
meal/dose marks, exact daily food mass, unchanged sensor streams, count changes,
dose quantization and day-prefix consistency. The full baseline replay verifies
both original V3 calendars. Runtime assertions check every arm's daily food totals
and exact sensor arrays. The optional calibration input transform was also
exercised by all 80 proposal refits.
