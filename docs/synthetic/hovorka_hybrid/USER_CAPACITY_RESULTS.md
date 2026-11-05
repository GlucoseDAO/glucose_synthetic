# Hovorka V8: 30-day user capacity above food-calendar variation

Date: 2026-10-29. **Stress-tested 4,096 coupled candidates: 17 pass the two-calendar
separation/population-summary selection, six survive the first fresh calendar,
and three survive a second fresh calendar. The final three-user pool fails two
realism checks, so no general useful-data capacity is qualified.** These are
conditional search results, not a three-user upper limit on the model.

This stress test asks how many **repeatably distinguishable
30-day behavioral user types** can be constructed with changes only a little
larger than changing the food calendar. That is narrower than counting parameter
vectors, and different from counting identified real people or useful forecasting
training data.

## Distance and controls

Sixteen anchors are frozen, one per calibration clinical context, choosing the
lowest-calibration-loss body/profile pair among previously fast-route-qualified
configurations. Bodies are not transferred to unfitted clinical templates. All
runs retain 40% fast / 60% slow meal routing, the original sensor process and
controller target. Annual drift is off. Every run has 30 scored days and seven
burn-in days.

A 30-day fingerprint contains mean CGM, time below 70, time above 250, absolute
five-minute step, glucose CV, one-hour autocorrelation, daily-mean SD and total
daily insulin. Features are normalized by robust between-person scales fitted
only on the first 14 days of the 16 calibration people, with declared scale
floors to prevent tiny denominators. It is an interpretable summary distance,
not a complete description of glucose trajectories.

For each anchor, eight food-calendar seeds establish a null distribution of
same-model fingerprint distances. Sensor noise is held **exactly fixed** in
this null experiment. The food-calendar generator changes actual/logged meals
and corresponding imperfect planned meal doses; it is therefore food-and-meal-
dose randomness, not grams alone. All predefined null seeds are retained,
including fragile calendars: this can make the threshold conservative.

The primary minimum distance is **1.25 times the larger parent's 90th-percentile
food-null distance**. New local variants must also be between 1.25 and 2 times
their own parent's food-null distance on both selection calendars: the experiment
cannot succeed by making extreme, far-away counterfactuals. Original anchor
models are exempt from the parent-relative lower bound but not pairwise separation.

Candidates share the same food and sensor arrays with their parent on each
selection calendar. Thus a paired difference comes from the candidate, not a
different random menu. Separation must hold on each of two independent selection
calendars, not just their averaged fingerprint. A fresh calendar then tests the
frozen selected set; both endpoints of any collision are removed, with no refill.

Controls give useful context:

- Four pseudo-users made only by changing food seeds count as **one** for all
  sixteen parents in a diagnostic reuse of the null samples. This is a sanity
  check, not an independent false-positive estimate.
- Applying a comparable constant threshold to two 30-day halves of 64 real
  people produces a maximum of **19 separated summary types**, not 64. The real
  control uses the median simulated noise floor, has different filtering and no
  third calendar. It shows the statistic is about coarse behavioral separation,
  not literal patient identity; 19 is not a real-population capacity ceiling.

## Two explainable perturbation families

**Response only:** vary peripheral insulin action, insulin absorption timing
and gut timing around the frozen body/profile pair. Log coordinates reflect
inside the already explored parameter support rather than extending it. The
hepatic equilibrium constraint is solved for every variant.

**Coupled clinical axes:** add habitual intake and insulin requirement. Basal
requirement and food budget remain inside the 16 calibration profiles' support.
Re-anchor all insulin gains to the changed basal; scale meal carbohydrate ratio
inversely with insulin requirement, and change physical food, recorded food and
planned meal insulin coherently. Planned insulin remains quantized to 0.05 U.
No direct CGM/target offset or extra noise manufactures distance.

Pilots test several perturbation radii. Response-only changes at log radius
0.48 reach a median parent-distance ratio of only **0.40**: ordinary calendar
variation is larger. Coupled changes reach about **1.53** at log radius 1.0,
but only 62.5% of pilot records pass numerical checks across both calendars.
Neither family meets the full pilot rule requiring at least 85% numerical
survival. Subsequent dense sampling is therefore a stress search of rejected
and passing candidates, not a promoted generator configuration. Some coupled
parameter changes are large even though their *observed fingerprint distance*
is constrained to be small.

Nested scrambled Sobol points preserve the previous candidates when the pool
grows. The initial studies test **1,024 candidates per family**. The coupled
family is extended to 4,096 with the first 1,024 fingerprints reused unchanged;
null distributions, radius, food/sensor seeds and quality rules are not retuned.

## Quality and selection rules

Before counting a candidate, both selection calendars must pass:

- Finite/nonnegative hidden states, at most 0.1% upstream Q1-stage repairs and
  at most 1% sensor clipping, scored-period and burn-inclusive checks.
- Mean, CV, low/high-glucose fractions and insulin dose inside the observed
  64-person 30-day development-reference envelope.
- Daily-mean SD between 60% and 150% of the real median. This heuristic excludes
  both near-flat and excessively variable trajectories; it is not proof of usefulness.

After this individual screen, a conflict graph marks pairs closer than the
food-null threshold. Initial greedy counts depend on ordering, so integer
optimization is also used to maximize the separated subset. A second version
requires sufficient strict-majority constraints for all nine population medians
to lie in the reference bands on both calendars, daily-mean variability to remain
within 70–130% of real, and daily TAR SD at least 60% of real. Solver count/bound
pairs certify only the sampled graph and these sufficient constraints.

The optimizer never observes the fresh confirmation calendar. Its quality
constraints are checked again after fresh-calendar rejection. The reused
64-person reference is a development reference, not final holdout validation.

## Initial 1,024-candidate results

| Measure | Response only | Coupled clinical axes |
|---|---:|---:|
| Candidates attempted | 1,024 | 1,024 |
| Numerically passing both selection calendars | 664 | 469 |
| Passing individual numerical/plausibility/variation screen | 419 | 243 |
| Passing individual screen and local-gap band | 48 | 80 |
| Maximum distance-separated subset | 6 | 11 |
| Maximum separated subset with population-median/variation constraints | 3 | 11 |
| Survivors on fresh optimized confirmation calendar | 2 | 7 |
| Confirmation population median gate | 9/9 | 9/9 |

The large individually passing pools themselves pass 9/9 cohort medians on both
selection calendars. They still cannot be counted as hundreds of distinct users:
most changes remain below food-seed variation or collide with nearby candidates.

The seven confirmed coupled candidates span only five originating clinical
contexts. Their daily-mean SD is 17.17 versus real 21.21, but daily TAR SD is
**3.98 versus real 8.02**: the latter fails the 60% target after rejection.
Daily-mean lag 1 is -0.061 versus real 0.181. Their exploratory day-shape coverage
proxy is **0.375**, precision proxy 0.688. The daily-summary classifier AUC of
0.549 does not cancel that full-day shape gap. Sampling uses seven owners per
source and sixteen days each (112 windows), and the overlapping-source encoder
standardizes level/scale; small sample and provenance limitations remain.

A same-calendar replay of the unchanged parents checks the *upper* local-gap
target on fresh data as well. Of five new variants in the seven-user subset,
only **two** stay in the original 1.25–2 parent-relative band; three move farther
away (ratios 2.13–2.66). Keeping the two original anchors plus the two persistently
small variants yields **four** candidate user types and 34,560 nominal rows.
That subset passes 9/9 broad medians and has daily-mean SD 18.04, but population
spread is only 15.28 versus real 26.90, and temporal dependence remains weak.
It is a limited pilot subset, not a general useful T1 corpus.

Changing the threshold changes the selection-calendar maximum substantially:

| Noise-floor rule | Response only | Coupled axes |
|---|---:|---:|
| 1.25 × median food-null distance | 14 | 25 |
| 1.00 × p90 food-null distance | 9 | 18 |
| **1.25 × p90, primary rule** | **6** | **11** |
| 1.50 × p90 food-null distance | 4 | 7 |

These are distance-only maxima in the initial candidate sets, not independently
confirmed useful-user counts. The looser median-null rule should not be presented
as a reliable way to manufacture more users.

## Interpretation

The experiment separates raw generation capacity from independently resolvable
variation. Thousands of local parameter vectors are easy to propose. Repeatable
phenotypic diversity grows much more slowly, and retaining that diversity together
with clinical coverage and stable month-long simulation is the limiting problem.
The controller can compensate for response changes, so physiological parameter
differences need not produce new observable glucose behavior.

Even confirmed separation is not a forecasting-utility test. Coverage of only
part of T1 may still be useful in a targeted pilot, but benefit is unmeasured.
No large pretraining corpus is qualified and no forecasting training starts from
these counts. Capacity remains conditional on eight features, the null estimate,
sampled parameter support, clinical sources and distance rule; it is not a
fundamental maximum number of Hovorka patients.

## Dense extension: 4,096 coupled candidates

The extension reuses all first-1,024 fingerprints, individual metrics, numerical
records and daily summaries **exactly**. It does not change the distance threshold,
radius, reference or selection calendars. The two main candidate sweeps (response
only and the nested coupled family) process **88,473,600 scored CGM samples**,
excluding reused prefixes, pilots, nulls and confirmation runs. Raw simulation
volume is therefore not the main obstacle; distinct, stable realism is.

| Candidate pool | Maximum distance-separated | Maximum also satisfying selection population-summary/variation constraints |
|---|---:|---:|
| 16 | 3 | 0 |
| 64 | 3 | 0 |
| 128 | 4 | 3 |
| 256 | 6 | 5 |
| 512 | 9 | 9 |
| 1,024 | 11 | 11 |
| 2,048 | 14 | 14 |
| 4,096 | **17** | **17** |

The integer solver proves these optima for the sampled conflict graphs, including
the 17-user upper bound *within this 4,096-point eligible search*. The curve has
not fully plateaued, so this is not a maximum for every possible parameter vector.
All variants originate from only **16 clinical profiles and 12 body templates**;
they are not thousands of independently identified anatomies.

At 4,096 proposals:

| Qualification stage | Remaining candidates/users |
|---|---:|
| Numerical pass on both selection calendars | 1,889 |
| Numerical + individual plausibility + variation | 980 |
| Also inside requested local-distance band | 303 |
| Maximum separated, population-summary-constrained selection | 17 |
| First completely new calendar: individual pass | 10 |
| First new calendar: collision-free | 13 |
| First new calendar: intersection of both requirements | **6** |
| Second new calendar, frozen six, no refill | **3** |

The first confirmation uses a new seed that was not used in the smaller search.
Both the unchanged parents and candidates are replayed with identical inputs.
All five new variants among the six retained users stay in the requested parent
gap band, with ratios **1.32–1.96**. Their pooled gate is 9/9; between-person SD is
26.73 versus real 26.90 and within-person SD 17.06 versus real 21.21. Daily TAR
SD 4.71 narrowly misses the 60%-of-real target of 4.81. Exploratory shape precision
and coverage are 0.583/0.625 (six real owners, six synthetic owners, sixteen complete
days each). These small-cohort diagnostics are not directly comparable with
earlier reports using different owners/counts, nor a forecasting-utility test.

The same six are then frozen for **a second fresh calendar**. There is no new
optimization, parameter adjustment or refill. Three fail numerical qualification:
two have scored-period clipping above 1%, and another fails a burn-inclusive
criterion despite a passing scored-period fraction. All six remain pairwise
separated: the loss is mainly stability/qualification, not merging identities.

The three survivors are `joint_009`, `joint_1892` and `joint_3449`: one original
anchor and two new local variants, with fresh parent-gap ratios **1.69 and 1.32**
for the variants. Their summaries show the population-selection problem:

| Final three-user pool | Result | Real 30-day reference |
|---|---:|---:|
| Broad median gate | **7/9** | — |
| Within-person daily-mean SD, mg/dL | 17.81 | 21.21 |
| Between-person daily-mean SD, mg/dL | **14.30** | 26.90 |
| Daily TAR>250 SD, points | **4.24** | 8.02 |
| Daily-mean lag 1 | 0.382 | 0.181 |

Five-minute movement and time in range fail; time in range reaches 91.69%.
Removing unstable users preferentially loses difficult T1 contexts, leaving a
pool that is too well controlled and spans only two originating clinical
contexts. This is why neither 980 individually passing candidates nor 17
selection-calendar types should be advertised as useful users.

![Candidate growth and independent qualification](USER_CAPACITY_STRESS.png)

![Population coverage before and after rejection](USER_CAPACITY_COVERAGE.png)

## Sensitivity and volume

For the dense 4,096-point pool, distance-only optima are 41 under 1.25 × the
**median** food-null distance, 29 under 1.00 × p90, **17** under the primary
1.25 × p90 rule, and 10 under 1.50 × p90. Only the primary selection receives
the independent confirmation sequence. These threshold-sensitive counts are
conditional estimates, not interchangeable useful-user claims.

Dropping insulin dose from the fingerprint, and recomputing the corresponding
CGM-only null/local gaps, reduces the dense distance maximum from 17 to **11**.
Part of the coupled gain therefore comes from insulin-requirement diversity,
not a proportional gain in glucose-shape diversity. Conversely, eight summary
features can miss real kinetic differences; this is not an exhaustive identity
or information-capacity metric.

| Count interpretation | 30-day rows | Percentage of train.parquet |
|---|---:|---:|
| 17 selected potential user types | 146,880 | 0.111% |
| Six after first fresh calendar | 51,840 | 0.039% |
| Three after both fresh calendars | 25,920 | 0.020% |

The final rows are individually passing and separated, but the **cohort is not
qualified** and forecasting usefulness is unmeasured. The table is nominal
volume, not quality-adjusted useful data. Matching 132,772,529 training rows at
30 days per stay would take 15,368 stays; this experiment does not justify that
many distinct useful stays. Four generated dynamic channels also do not supply
the full training schema.

## Decision

**The supported result is a handful of repeatably separated candidates, with
low-tens potential on selection calendars—not hundreds or thousands of verified
useful users.** Three is a confirmed subset from one frozen selection; different
selections or mechanisms may yield more. A global useful-user capacity remains
unknown, and no general T1 corpus passes the complete realism/coverage criteria.

Keep coherent insulin-requirement/food scaling as a useful mathematical component.
Before increasing the user count, fit stable *joint* body/treatment/food regions
across several calendars and retain hard-T1 context quotas. Marginal parameter
bounds alone do not establish a realistic joint population. Persistent meal
composition/timing and adherence/controller styles are possible next dimensions
to fit and test separately; simply increasing day-level randomness raises the
food-seed floor rather than creating identifiable users. Do not weaken the
distance or clipping criteria just to enlarge the count. No forecasting training
was started.

## Evidence, artifacts and verification

Frozen [summary](USER_CAPACITY_SUMMARY.json),
[response-only study](USER_CAPACITY_RESPONSE.json),
[initial coupled study](USER_CAPACITY_COUPLED.json),
[dense search and both confirmations](USER_CAPACITY_DENSE.json), and
[initial controls/diagnostics](USER_CAPACITY_DIAGNOSTICS.json) accompany this report.
The final candidate dataset is
`data/output/hovorka_hybrid_v8_coupled_capacity_4096_complete/repeat_confirmation/joint_calendar_3.parquet`.
The parent folder preserves protocols, nulls, all fingerprints/metrics, exact
packing bounds, rejection reasons, source snapshots and intermediate candidate
parquets. The root `result.json` is the initial greedy screen; use
`capacity_summary.json` and the optimized/repeat confirmation folders for the
final count. Do not confuse the earlier seven-user exploratory subset with the
final three-user repeat-confirmed subset.

Representative commands (use a new output directory when replaying):

```powershell
uv run --no-sync --with numba python -m synthetic.hovorka_hybrid.user_capacity
uv run --no-sync --with numba python -m synthetic.hovorka_hybrid.user_capacity --clinical-axes --output data/output/hovorka_hybrid_v8_coupled_capacity
uv run --no-sync --with numba python -m synthetic.hovorka_hybrid.user_capacity --clinical-axes --per-parent 256 --extend-from data/output/hovorka_hybrid_v8_coupled_capacity --output data/output/hovorka_hybrid_v8_coupled_capacity_4096_complete
uv run --no-sync python -m synthetic.hovorka_hybrid.capacity_analysis --run data/output/hovorka_hybrid_v8_coupled_capacity_4096_complete
uv run --no-sync --with numba python -m synthetic.hovorka_hybrid.confirm_capacity --run data/output/hovorka_hybrid_v8_coupled_capacity_4096_complete --seed 20276719
uv run --no-sync --with numba python -m synthetic.hovorka_hybrid.confirm_capacity --run data/output/hovorka_hybrid_v8_coupled_capacity_4096_complete --repeat-confirmed --seed 20276993
```

`--anchor-control` replays the unchanged parents on the same confirmation seed.
Completed folders are protected from overwrite. Earlier experiments and real
data remain unchanged. **45 focused tests passed**; seven capacity tests were
also rerun on the final code. Checks include nested 4,096-point prefixes,
parameter support, coherent dose/food scaling, seed-level duplicate rejection,
pair-specific thresholds, rejecting both collision endpoints, exact packing
bounds and realism constraints. The extension's original 1,024 fingerprints,
metrics, daily summaries and numerical records were verified identical.
