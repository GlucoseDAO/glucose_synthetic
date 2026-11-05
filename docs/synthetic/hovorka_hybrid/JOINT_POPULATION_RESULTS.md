# Extended Hovorka V3: joint population fitting and size qualification

Date: 2026-10-29. **Population realism and candidate volume improved; useful
training-data capacity is still unproven.** V3 fixes the previous template-transfer
mistake by fitting every proposed body/profile pairing jointly. It also adds
two-calendar feasibility, balanced clinical representation, a stress test,
a prospective third calendar and a full-day shape comparison.

Frozen evidence: [main result](JOINT_POPULATION_RESULTS.json),
[prospective check](PROSPECTIVE_RESULTS.json),
[window-shape diagnostics](WINDOW_SHAPE_RESULTS.json), and
[window sampling](WINDOW_SAMPLING.json). V1/V2 results remain unchanged.

## Main outcome

| Measure | V2 fitted composition | V3 balanced joint pool | Real T1 reference for V3 |
|---|---:|---:|---:|
| Generated configurations in main audit | 32 | 80 | 64 real people |
| Scored continuous days per calendar | 45 | 60 | 60 |
| Broad realism checks, two calendars | 8/9 / 8/9 | 8/9 / 8/9 | — |
| Records passing numerical/clipping checks, each calendar | 26 / 26 | 67 / 66 | — |
| Records passing both calendars | 25 | 61 | — |
| Within-person daily-mean SD, mg/dL | 17.12 / 16.64 | **18.31 / 18.52** | 21.14 |
| Between-person daily-mean SD, mg/dL | 36.29 / 39.40 | **26.29 / 26.48** | 25.55 |
| Within-person daily TAR>250 SD, percentage points | 4.78 / 5.83 | **7.05 / 6.84** | 8.46 |
| Daily-mean lag-1 | 0.214 / 0.184 | 0.267 / 0.268 | 0.225 |
| Daily-summary classifier AUC | 0.670 / 0.688 | 0.716 / 0.702 | Chance ideally near 0.5 |

The V2-to-V3 table is a development comparison, not a single-change causal
ablation: V3 changes the selection process, parameter grid, pool size, random
streams and scored duration. Its own real/synthetic comparisons use matched
60-day records. Daily variability now reaches **87–88% of real**, and population
spread is **103–104% of real**, correcting V2's excessive between-person spread.
The classifier did not improve over V2; matching hierarchy does not solve every
distributional difference.

A stricter classifier check keeps every template variant derived from the same
clinical profile in one fold. Its AUC is **0.701** (64 real parent groups and
16 synthetic parent groups), consistent with the coarse day-level result.
This avoids treating the 80 derived records as 80 independent clinical sources.
[Grouped result](FAMILY_CLASSIFIER.json).

## What changed in construction

The physiological equations and treatment policy remain the extended-Hovorka
integration and V2 discrete controller. Physiological drift, exercise and new
organs are still absent. Sensor SD remains 5 mg/dL and AR coefficient 0.85.

The calibration protocol changes as follows:

1. Propose **96 unique body/profile pairings**, six templates per clinical
   profile. All 20 packaged bodies and all 16 calibration profiles participate.
   The first 32 assignments reproduce the earlier assignment order.
2. Fit each actual pairing, rather than transferring another template's
   multipliers. The grid contains 36 combinations: peripheral gain
   0.125/0.25/0.5/1, insulin time 0.4/0.6/1, and meal time 0.4/0.6/1. The expanded
   timing/range search addresses prior boundary choices; these exploratory
   values are not established clinical parameter bounds.
3. Preserve fasting equilibrium by solving endogenous production, as in V2.
   Score each candidate on **two independent 14-day calibration calendars**,
   each after seven warmup days. Targets use only the first 14 real days of the
   same 16 calibration people. No development-audit statistic enters fitting.
4. Require numerical feasibility on **both** calibration calendars. A good
   average fit cannot compensate for one invalid rollout. Rank feasible choices
   by mean discrepancy, a worst-calendar term and a mild log-parameter penalty.
5. Preserve equal profile quotas before the audit. Ninety-three of 96 pairings
   had a feasible candidate. Profiles had five or six feasible pairings each;
   select the best five per profile, yielding **80 records**. This avoids
   overweighting easier profiles after rejection.

The search considers 3,456 parameter/pairing combinations before constraint
rejections, with two calendar evaluations each. Batch results are checkpointed
with code, input-cache and upstream provenance checks. The whole main program
took about **243 seconds** locally. It writes **2,764,800 audit rows**, excluding
warmup and calibration rollouts. This is attempted experimental output.

Random streams are now keyed to the clinical profile, body and master seed.
Adding/removing records, changing batch order or extending the simulated stay
does not change the existing record's input history. All parameter candidates
for a pairing see the same meals and sensor errors within a calendar.

Source: [population.py](../../../src/synthetic/hovorka_hybrid/population.py).
The derivative still comes from external py-mgipsim commit
`b985f8c2ea385d1b2b8480957b730866e07772f1`; upstream equations were not vendored.

## Realism and remaining bias

The main medians below use all 80 attempts. Values show calendars 1 / 2.

| Metric | Real median | V3 synthetic |
|---|---:|---:|
| Mean glucose, mg/dL | 154.80 | 149.25 / 151.66 |
| Glucose CV, % | 34.53 | 28.74 / 28.02 |
| Time 70–180, % | 66.49 | 77.12 / 75.65 |
| Time below 70, % | 2.37 | 0.347 / 0.362 |
| Time above 250, % | 7.59 | 3.84 / 3.33 |
| Absolute five-minute change, mg/dL | 3.83 | **2.814 / 2.868** |
| Meal rise, mg/dL | 41.00 | 54.13 / 57.12 |
| Logged carbohydrates including rescue, g/day | 135.33 | 106.52 / 103.66 |
| Insulin/day, U | 37.25 | 35.42 / 35.25 |
| Basal share, % | 52.31 | 52.36 / 50.66 |
| Boluses/day | 8.63 | 5.54 / 5.35 |

The ninth broad-gate failure is still five-minute change, below real p10
**2.878 mg/dL**. The second calendar narrowly misses, but that is not the only
remaining problem. CV and low/high-glucose exposure are still biased toward
better control; time below 54 has synthetic median zero, outside the non-gate
reference band. A future version must reproduce conditional dynamics and tails,
not merely move a marginal number across a threshold.

A calibration-only curvature check gives second-difference robust SD 2.965
mg/dL. Under a locally smooth glucose trajectory and the current AR coefficient,
this would imply observation-error SD about 3.69 mg/dL, below the current 5.
That calculation does not identify the sensor process separately from biological
curvature, but supplies no justification for increasing noise simply to pass
the step gate.

Per-metric denominators are in the JSON. Missing diaries and too few eligible
logged meals can reduce a metric's sample count. No records are dropped from
the main audit because of their outcomes.

## Long-run survival and selection bias

All 80 selected configurations pass a two-day large-meal/delayed-dose stress
check: 40–90 g meals, doses delayed 45 minutes, ordinary controller/rescue
behavior, and the fixed hidden-state/Q1 numerical criteria. Device clipping is
reported but is not a veto for this stress challenge. Passing that challenge
does not establish rare-event safety or real intervention-response validity.

The two 60-day calendars qualify 67/80 and 66/80 records under the existing
criteria: no invalid hidden states, no more than 0.1% Q1 RK-stage repairs, and
no more than 1% CGM clipping per record, including warmup. **61/80 pass both.**
One record has negative hidden states in the second main calendar; maximum
individual Q1 repair fractions are 1.37% / 1.67%, despite zero medians. These
failures remain visible. The short calibration and two-day stress checks still
miss some long-tail instability.

A separate prospective check takes those 61 computational survivors, freezes
their coefficients and policies, and generates a third independent 60-day
calendar. **56/61 (91.8%) survive.** Its all-attempted cohort passes 8/9 broad
checks; daily-mean SD is 17.07 versus 21.14 real, population spread 26.92 versus
25.55, and daily-summary AUC is 0.747. Five-minute change still fails at 2.793.
No refitting or sensor/policy adjustment occurs in this stage.

Crucially, the final 56 cover only **15 of the 16 clinical profiles**. Both
survivors associated with `ReplaceBG:288` fail the third calendar. That profile
has sparse logged food and high recorded bolus use; the fixed missing-food
hypothesis may be wrong, but the present experiment does not establish the
cause. It cannot be silently removed from a claim about full-cohort realism.
Other failure reasons and the altered profile mixture are retained. Equal-profile
sampling weights are saved for the 61-record prospective pool; weights cannot
restore a context with zero surviving configurations.

Source: [qualify_population.py](../../../src/synthetic/hovorka_hybrid/qualify_population.py).

## Full-day shapes: a stronger realism check

The prescribed `glucose embed compare` command now checks 24-hour CGM windows
with the existing JEPA encoder. To avoid letting the first few people supply
most windows, the inputs contain **32 people/configurations per source, four
fully observed contiguous days each**: 128 real and 128 synthetic windows.
Fifty-seven of the 64 real people had at least four eligible complete days;
32 were sampled. Glucose is never filled and within-window gaps are rejected.
The selected synthetic records come from the main pool, not a post-hoc
realism-filtered subset.

The CLI reports median synthetic-to-real cosine distance **0.114**. A two-sided
follow-up uses equal 64-window samples and real reference halves split by
person, across three fixed splits:

- Synthetic-to-real median distance is **1.21–1.39 times** the real-to-real floor.
- Real-to-synthetic median distance is **1.35–1.50 times** that floor.
- At the real-to-real p90 radius, median synthetic proximity is **65.6%** and
  real-window coverage is **64.1%**. These are exploratory global-radius proxies,
  not formal precision/recall or percentages of T1 physiology covered.

[PCA figure](V3_WINDOW_PCA.png) shows a visible shift between the window clouds.
Thus matching daily mean/spread is insufficient: the model still misses real
day shapes and also generates atypical shapes. This supports improving event
patterns and effective dynamics rather than adding observation noise.

The encoder normalizes each window, removing absolute level and scale. It was
trained on Loop/AI-ready source families, overlapping families in this project;
its result is exploratory, not an independent final certificate. The complete-day
requirement also selects cleaner records, and the small sample is correlated
within people and shared clinical profiles. The two-sided comparison is a
diagnostic, not a forecasting test.
Implementation: [window_audit.py](../../../src/synthetic/hovorka_hybrid/window_audit.py).

## Are we heading toward more useful data?

**We have evidence for a larger, better matched candidate pool. We do not yet
have evidence for a larger qualified training corpus.**

V2 had 25 records pass both 45-day calendars. V3 has 61 pass both 60-day
calendars, then 56 survive a new one. Counting just one tested calendar per
surviving configuration gives **967,680 nominal rows versus 324,000 for V2**,
about three times as many computationally passing rows. Counting three
calendars would give 2,903,040, but that must not be mistaken for a continuous
180-day stay or new body identities. The missing clinical context and realism
failures prevent crediting either number as useful training capacity.

There are still only 16 empirical clinical profiles and 20 packaged bodies.
The expanded set is not 80 independent newly validated metabolic types. Many
fits are near-tied: selected pairings have median two alternatives within 0.1
objective, and some have seven. Standardized parameter counts and seeds cannot
be converted into an independent-person or train-sized capacity claim.

Matched second-calendar separation remains exploratory: median ratio 1.054,
27/80 above the 1.25 point rule, with no confidence-bound qualification.
It neither establishes new identities nor proves that stationary samples stop
helping a learner. Useful scale ultimately requires real-held-out forecasting
dose-response, alongside fidelity and coverage. Pretraining and bulk release
remain stopped at this stage.

## Next priorities

1. Fit uncertainty over **actual food, perceived food and logging**, especially
   for sparse-diary/high-dose profiles. A single imputed food budget can force
   physiology to absorb the wrong explanation and lose difficult contexts.
2. Fit richer within-day event/response structure against the real windows:
   meal count, timing and appearance, treatment decisions and bounded effective
   demand changes. The current fixed three-meal/rest-only setup is a plausible
   contributor to the shape gap, not an established explanation of it.
3. Qualify those joint configurations across longer and more varied calibration
   contexts before growing the profile library or running a forecasting utility
   curve. Keep the fixed clinical mixture visible before and after rejection.

## Reproduction and verification

```powershell
uv run --no-sync --with numba python -m synthetic.hovorka_hybrid.population
uv run --no-sync --with numba python -m synthetic.hovorka_hybrid.qualify_population
python -m synthetic.hovorka_hybrid.window_audit prepare
uv run --no-sync glucose embed compare --real data/output/hovorka_hybrid_v3/window_audit/real_balanced.parquet --synthetic data/output/hovorka_hybrid_v3/window_audit/synthetic_balanced.parquet --out-dir data/output/hovorka_hybrid_v3/window_audit/cli --windows 128 --seed 42
python -m synthetic.hovorka_hybrid.window_audit compare
python -m synthetic.hovorka_hybrid.window_audit family
```

Use the existing project Python for the plain `python` commands. Outputs and
candidate checkpoints are under `data/output/hovorka_hybrid_v3/`. Completed
experiments are protected against overwrite; use a new output directory for
reproduction. Candidate fitting can resume only under its unchanged protocol.

**25 focused tests passed.** New checks cover unique joint proposals,
multi-calendar hard feasibility, preservation of clinical coverage, invariant
input streams under pool growth/reordering/longer stays, and rejection of
missing/gapped embedding windows. Existing physiological equilibrium,
conservation, quantization, integration and past-only causality checks still pass.
