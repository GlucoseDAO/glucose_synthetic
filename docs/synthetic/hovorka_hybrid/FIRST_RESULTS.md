# Extended-Hovorka hybrid: first results

Date: 2026-10-27. **Decision: keep this as a research prototype; do not scale or
pretrain on its output.** The new composition is implemented in
[src/synthetic/hovorka_hybrid](../../packages/synthetic/hovorka_hybrid/README.md).
Frozen measurements and the full experiment manifest are in
[FIRST_RESULTS.json](FIRST_RESULTS.json).

The first result is informative: coupling a body's basal equilibrium to its
assigned treatment produces an exact stationary starting point. Feedback then
improves numerical qualification and mean glucose, but suppresses too much
daily variation. Fixed dosing preserves daily variation at the cost of an
overly hyperglycemic and heterogeneous population. **Neither policy currently
produces realistic T1 data.**

## What was built

The backbone calls the existing external py-mgipsim extended-Hovorka equations,
commit `b985f8c2ea385d1b2b8480957b730866e07772f1`. Upstream GPL-3.0 code was not
copied into this repository.

This is a new construction, not a rerun of the previous failed ABC posterior:

- Use all 20 bundled body templates and 16 clinical profiles from the existing
  calibration partition to compose 32 records. No independent parameter jitter
  or daily physiological drift is added.
- Anchor each template to its assigned basal at fasting glucose 6 mmol/L
  (108.1092 mg/dL). All three insulin-action gains are scaled jointly by the
  upstream equilibrium basal divided by the assigned clinical basal. Other body
  parameters remain intact; the template carb ratio receives the same sensitivity
  scaling. This is a mechanistic constraint, **not a fitted physiological
  posterior or an established patient-specific carb ratio**.
- Estimate basal, logged-food budgets and provisional policy targets from only
  the first 14 days of the 16 calibration people. Targets use observed CGM p35,
  bounded to 100–160 mg/dL; actual clinical targets are unknown.
- Separate actual food from logged food. Seven of 16 profiles have fewer than
  60 logged g/day. Their assumed actual intake uses the better-logged profiles'
  median, 123.79 g/day, while their lower logging probability is preserved.
  This is an explicit missing-diary hypothesis, not an identified diet.
- Generate three stochastic meals/day, delayed/imperfect meal doses, occasional
  missed doses and glucose-triggered rescue food. A bounded AR process affects
  daily **meal budgets**, not physiology. Calibration estimates its lag parameter
  as 0.587; fitted log SD 0.744 is capped at the predeclared 0.6 guardrail. Other
  settings, including 12% missed meal doses and 85% meal-dose fraction, are
  research assumptions.
- Compare fixed basal with causal feedback basal using identical bodies,
  exogenous meal schedules, planned doses and sensor-error sequences. Both arms
  permit rescue food. Feedback changes subsequent delivered insulin and can
  therefore change rescue events; it reads only current/past glucose and prior
  doses. Extra insulin is delivered as pulses, not merely relabeled afterward.
- Keep activity at rest and sensor error separate: stationary SD 5 mg/dL, AR
  coefficient 0.85. No exercise, new organ model or sensitivity-drift process
  complicates this first comparison.

Each arm ran **32 records × two independent calendars × 45 scored days**, after
seven burn-in days per calendar: **829,440 written rows per arm**, 1,658,880 total.
Numerical checks include burn-in. The full screening program took 41.2 seconds
in the local optional-numba environment, excluding separate test runs.

The reference is 45 days each from 64 other T1 people in the frozen cache.
These people are disjoint from the 16 calibration people, but their aggregate
results have informed earlier experiments: this is a development audit, not an
untouched final holdout. It is a relatively complete pump-record subset, not
all T1 therapy populations. AI-ready groups are not pooled into this reference.

## Numerical checks

The equilibrium's maximum absolute state derivative was **3.77e-15**. The new
driver matched the previous compiled RK4 driver exactly on a meal-plus-insulin
scenario. Reducing the internal step from one minute to half a minute changed
that trajectory by at most **3.10e-6 mg/dL**. A causality test confirmed that
changing future food cannot change earlier glucose, dose or event outputs.

All 32 bodies increased glucose after a matched 40 g meal; all 32 lowered it
after a 0.25 U insulin challenge. The meal challenge numerically qualified 32/32,
but the insulin challenge qualified 31/32. Directional responses are sanity
checks, not validation against real intervention responses.

SI multipliers ranged from 0.371 to 7.591, median 1.442. Two records paired with
the same pediatric clinical profile exceeded the diagnostic 5× multiplier flag.
They were retained and reported. This exposes the limitation of assigning
clinical profiles to body templates without validated age/body-size matching.

Long-run numerical qualification requires all hidden states finite/nonnegative,
no more than 0.1% upstream Q1 RK-stage repairs and no more than 1% sensor clipping
per person. All trajectories had finite, nonnegative hidden states, but some
still depended on upstream Q1 constraint repairs or excessive device clipping.

| First-screen measure | Real T1 | Fixed basal: calendars 1 / 2 | Feedback basal: calendars 1 / 2 |
|---|---:|---:|---:|
| Numerical qualification, records | — | 24/32 / 27/32 | 31/32 / 30/32 |
| Records qualifying in both calendars | — | 24/32 | 30/32 |
| Broad realism metrics passed | — | 5/9 / 6/9 | 4/9 / 4/9 |
| Sensor-clipped samples, % including burn-in | — | 1.73 / 1.27 | 0.156 / 0.150 |
| Between-person SD of daily means, mg/dL | 26.04 | 39.83 / 36.01 | 18.38 / 17.85 |
| Median within-person daily-mean SD, mg/dL | 21.42 | 23.60 / 24.73 | 8.27 / 7.46 |
| Median within-person daily TAR>250 SD, percentage points | 8.25 | 12.21 / 13.74 | 2.12 / 1.68 |
| Daily-mean lag-1 | 0.193 | 0.417 / 0.449 | 0.207 / 0.227 |
| Grouped daily-summary classifier AUC | Ideally near chance after matching | 0.916 / 0.912 | 0.880 / 0.888 |

The largest individual Q1 repair fraction was 12.4% with fixed basal and 1.23%
with feedback in calendar 1, despite both medians being zero. Median-only
numerical summaries would conceal those failures. Realism below includes all
32 attempted records in each arm; no failing profiles were discarded to improve
the score.

## What fails realism

Cells below are **medians across people**; synthetic cells show calendar 1 / 2.
Use this experiment's own 64-person reference bands, rather than older bands
from different cohorts or recording lengths.

| Metric | Real median [p10–p90] | Fixed basal | Feedback basal |
|---|---|---:|---:|
| Mean glucose, mg/dL | 157.04 [124.69–183.30] | 185.60 / 178.64 | 143.85 / 146.76 |
| Glucose CV, % | 34.49 [27.03–43.12] | 20.20 / 20.12 | 16.74 / 16.93 |
| Time 70–180, % | 66.56 [50.72–88.21] | 54.50 / 60.06 | 89.80 / 91.16 |
| Time below 70, % | 2.45 [0.34–5.79] | 0.00 / 0.00 | 0.00 / 0.00 |
| Time above 250, % | 7.56 [0.51–20.15] | 6.15 / 4.51 | 0.39 / 0.36 |
| Absolute five-minute change, mg/dL | 3.83 [2.87–5.44] | 2.39 / 2.36 | 2.41 / 2.38 |
| Meal rise, mg/dL | 41.50 [25.25–66.00] | 38.20 / 39.43 | 38.16 / 37.40 |
| Logged carbohydrates/day, g | 136.69 [46.44–230.93] | 103.45 / 106.09 | 103.45 / 105.41 |
| Insulin/day, U | 36.81 [15.27–72.07] | 24.57 / 24.47 | 26.99 / 27.04 |

Both arms lack glucose CV, hypoglycemic time and realistic five-minute changes.
Feedback additionally misses time in range and hyperglycemic time: it makes
the simulated population too consistently controlled. Fixed basal misses mean
glucose in calendar 1. Its fairly realistic spread of daily means therefore
does not imply realistic glucose trajectories.

The treatment channels also fail important non-gate checks. Median boluses/day
are only **2.67** with fixed basal but **178.5 / 173.0** with feedback, versus
**8.24** real. Basal share is **82.6 / 82.8%** and **74.9 / 75.2%**, versus
**51.6%** real. The generic micro-pulse policy is not a validated representation
of the devices in this audit. Its meal-bolus budget is also small: median
planned meal insulin is 3.76 / 3.66 U/day. Matching total insulin broadly does
not establish the correct timing or basal/bolus allocation.

The feedback policy has no device-specific dose quantization or minimum pulse
size: every positive extra delivery counts as a bolus. That is part of the
behavior-model limitation, rather than evidence that this audit needs hundreds
of recorded boluses/day. Also, clipping daily log-food multipliers makes their
lognormal mean correction approximate. Actual realized food and planned-dose
budgets are saved per person in the JSON; nominal profile budgets should not be
assumed to equal realized arithmetic means exactly.

## Variability, novelty and capacity

The paired comparison supports a specific causal conclusion **within this
simulator**: the feedback policy improves numerical qualification but compresses
within-person daily-mean variation to **35–39% of real**, and daily
hyperglycemic-time variation to **20–26% of real**. Similar daily lag does not
compensate for those missing amplitudes.

Fixed basal gives 110–115% of real within-person daily-mean SD, but between-person
spread is 138–153% of real, daily persistence is too high, and raw glucose CV is
too low. It generates people with different average levels and slow excursions
without enough realistic variation within their glucose traces. This is why
matching one hierarchy statistic is insufficient.

Three noise-free challenge features have participation ratio 1.83. This limited
representation cannot establish full response dimension or a number of new
physiological identities. We still have only 20 template bodies and 16 empirical
clinical profiles, not 32 newly validated metabolic types.

Matched 10-day-versus-10-day second-calendar comparisons yielded median ratios
of **1.067 fixed** and **1.000 feedback**, relative to the within-calendar floor.
Twelve and thirteen of 32 records respectively exceeded the exploratory 1.25
point threshold. There are no confidence-bound or physiological-coverage
qualifications, so these are not extra qualified identities.

Prefix/tail coverage comparisons also use equal sample sizes. They generally
approach the sampling floor, especially with feedback. They do **not** prove
that further independent samples cannot help a learner or establish a useful-day
ceiling. No capacity is credited while realism fails. One fixed-basal calendar
has nine daily pairs below 5 mg/dL RMSE, including a clipped duplicate; the other
fixed calendar and both feedback calendars have none. Lack of duplicates does
not itself establish useful information.

**No train-sized useful corpus or forecasting benefit is established.** The
written 1.66 million rows are attempted experimental output, not qualified
pretraining data. Forecast training was not run after these realism failures.

## What this suggests for the next decision

Keep the equilibrium check, explicit food/logging distinction, causal policy
interface and paired experiment harness. The new solver and accounting are
usable foundations. However, improvement over the previous ABC pilot cannot be
attributed solely to anchoring: bodies, inference, food and policy also changed.
Only the fixed-versus-feedback comparison here is paired.

The most useful next experiment is **joint calibration of meal-related insulin
action and therapy under the fasting-equilibrium constraint**. Scaling all SI
gains and the template carb ratio together matches basal balance mechanically
but does not guarantee correct meal dosing or basal/bolus allocation. The core
already has separate insulin-action pathways; test whether identifiable
combinations can fit fasting balance and meal responses without adding new
organ equations. Missing food and controller corrections must remain explicit
confounders, rather than being assigned to physiology automatically.

Then test a calibrated mixture of treatment behaviors with realistic pulse
timing, followed by a small, bounded, data-fitted demand/action process if daily
variation remains deficient. Do not simply weaken feedback until CV passes,
increase sensor noise to manufacture variability, or restore arbitrary daily
SI drift. Those changes could repair a marginal number while breaking a
different conditional response.

This report stops at the requested first results; no policy sweep or further
physiological model expansion was performed against the audit.

## Reproduction and checks

Commands and settings are in the
[implementation README](../../packages/synthetic/hovorka_hybrid/README.md).
Local per-calendar parquets, realism tables and manifests are under
`data/output/hovorka_hybrid_v1/`. The frozen JSON here contains the complete
manifest and numerical results.

**15 focused tests passed** across the new model, reused Hovorka integration and
reference statistics. They include equilibrium coupling, conservation of actual
meal mass, missing-diary handling, exclusion of calibration data after day 14,
RK4 reference agreement, half-step accuracy, and future-input causality. They
establish software/numerical checks, not clinical validity.
