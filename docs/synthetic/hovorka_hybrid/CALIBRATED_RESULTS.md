# Extended Hovorka: constrained response and treatment calibration

Date: 2026-10-28. **Realism improved substantially; the generator remains
unqualified for pretraining or scaling.** Frozen measurements are in
[CALIBRATED_RESULTS.json](CALIBRATED_RESULTS.json), with the controlled transfer
check in [TEMPLATE_TRANSFER.json](TEMPLATE_TRANSFER.json). The
[first experiment](FIRST_RESULTS.md) remains unchanged.

The fitted composition passes **8/9 broad realism checks in both calendars**,
versus 4/9 for v1's feedback arm. Its day-summary real/synthetic classifier AUC
falls to **0.670 / 0.688**, and daily variability approaches the real reference.
However, the remaining problems are broader than one failed smoke metric:
only 25/32 records meet numerical/clipping criteria in both calendars,
between-person spread is excessive, and fitted settings transfer poorly between
body templates. Neither the written row count nor 8/9 medians establishes
useful training data.

## What changed

V1 coupled basal need and meal dosing too tightly: scaling the body's insulin
gains also scaled its packaged carb ratio. That produced too little meal insulin,
and near-continuous feedback then compensated with excessive small pulses.
V2 separates these roles while preserving a physiological constraint.

**Physiology.** Three bounded response axes vary relative to each anchored body:
peripheral insulin gains together (0.25/0.5/1), insulin absorption time (0.6/1),
and meal appearance time (0.6/1). Hepatic insulin gain and assigned basal remain
fixed. The upstream derivative is affine in endogenous production at fasting
glucose 6 mmol/L; production is solved so the new body's fasting flux balances.
This avoids changing CGM or basal simply to repair a parameter perturbation.
There are no additional organ equations, exercise inputs or daily physiological
drift. The EGP feasibility envelope is an exploratory 0.2–5 ratio to the anchor,
not a validated clinical parameter range.

**Treatment.** Only the first 14 days of the 16 calibration people supply bolus
budgets, dose frequency and descriptive dose/meal association. For better-logged
profiles, insulin within −15 to +50 minutes of a logged meal helps estimate an
association fraction; sparse diaries use the other eligible profiles' median,
0.793. This does not prove that each associated dose was a meal dose. The
existing unlogged-food hypothesis remains explicit.

Effective carb ratios now follow the empirical meal-insulin budgets rather
than packaged ratios. The simulator compensates the expected meal-dose budget
for the fixed 12% missed-dose hypothesis, then adds dose error. No profile hit
the 2–80 g/U ratio guardrail. Both meal and correction doses use a 0.05 U
quantum. Corrections use current/past glucose, dose history and estimated active
carbohydrate/insulin, with profile-dependent cooldowns of 15–120 minutes and
bounded pulse size. Basal can suspend during low-glucose conditions. This is an
explainable research policy, not a calibrated commercial pump model.

The correction policy assumes current actual consumption as a proxy for
perceived food, even when it is not logged. That is a stated modeling
assumption; actual intake, perceived counts and recorded food are not fully
identified by these records. No future food or glucose enters its decisions.

**Food and observation.** The clipped daily log-food process now uses its exact
stationary expectation for normalization, removing v1's small arithmetic-mean
bias. Sensor SD stays at 5 mg/dL with AR coefficient 0.85. Observation noise was
not increased to pass a realism threshold.

Implementation: [calibrated.py](../../../src/synthetic/hovorka_hybrid/calibrated.py),
[screen_v2.py](../../../src/synthetic/hovorka_hybrid/screen_v2.py).

## Fitting and evaluation separation

The finite grid contains **12 combinations per calibration profile**, 192
candidate simulations in total. All combinations satisfied the fasting
construction constraints. Each runs seven warmup days and 14 scored days.
A fixed robust objective compares glucose, meal-rise, treatment and daily-spread
summaries with that person's first 14 real days; solver/clipping violations
receive explicit penalties. A small shrinkage penalty favors the cohort's best
combination. No audit-person statistic enters the objective.

The cohort's best shared combination was peripheral gain 0.5, insulin time 0.6
and meal time 1.0. Profile-specific choices differ. **Eight of 16 profiles have
multiple grid points within 0.1 penalized loss**, and five select the lowest
peripheral gain tested. These are uncertainty/boundary warnings, not evidence
that the chosen coefficients are uniquely identifiable physiological traits.
This is penalized distribution matching, not a converged posterior.

After fitting is frozen, weeks 3–4 of calibration people provide a separate
time-period distribution check. Then 64 different T1 people provide the main
45-day development reference. This reference is the same cleaner pump-record
subset used previously; it is **not** a fresh final audit. AI-ready groups stay
separate and do not make a T1 pass easier.

The main paired arms are:

- **Policy only:** new food/treatment process on unchanged v1-anchored bodies.
- **Calibrated core:** the same process with fitted response axes and balanced
  endogenous production. Clinical inputs, planned meal doses and sensor errors
  are paired. Body-derived correction scales and action-memory estimates change
  with the core, so the comparison concerns the coupled physiology/policy system.

Both arms use the same 32 template assignments as v1, two independent calendars,
seven burn-in days and **45 scored days**: 829,440 written rows per arm,
**1,658,880 audit rows total**. Short calibration simulations and the later
diagnostic are not credited as extra useful data. The main program took
41.8 seconds locally, excluding tests and the extra transfer diagnostic.

## Main results

Synthetic entries show calendar 1 / calendar 2; glucose/treatment metrics are
medians across people. All 32 attempts are included, including invalid records.

| Measure | Real T1 | V2 policy only | V2 calibrated core |
|---|---:|---:|---:|
| Broad realism checks passed | — | 5/9 / 4/9 | **8/9 / 8/9** |
| Numerical/clipping qualification | — | 15/32 / 15/32 | 26/32 / 26/32 |
| Sensor-clipped samples, % including warmup | — | 3.76 / 3.83 | 0.598 / 0.656 |
| Mean glucose, mg/dL | 157.04 | 110.06 / 109.08 | 141.36 / 138.07 |
| Glucose CV, % | 34.49 | 36.04 / 37.09 | 28.72 / 27.61 |
| Time 70–180, % | 66.56 | 80.33 / 80.18 | 82.30 / 82.42 |
| Time below 70, % | 2.45 | 11.94 / 11.42 | 0.84 / 0.90 |
| Time above 250, % | 7.56 | 0.30 / 0.47 | 2.13 / 2.13 |
| Absolute five-minute change, mg/dL | 3.83 | 2.50 / 2.50 | **2.70 / 2.70** |
| Meal rise, mg/dL | 41.50 | 26.40 / 26.50 | 55.04 / 50.37 |
| Logged food including rescue, g/day | 136.69 | 200.25 / 239.96 | 107.77 / 113.80 |
| Total insulin, U/day | 36.81 | 29.99 / 29.90 | 36.50 / 34.97 |
| Basal share, % | 51.61 | 51.64 / 50.67 | 50.98 / 50.68 |
| Boluses/day | 8.24 | 4.19 / 3.88 | 4.88 / 4.79 |
| Within-person daily-mean SD, mg/dL | 21.42 | 14.86 / 14.52 | 17.12 / 16.64 |
| Between-person SD of daily means, mg/dL | 26.04 | 21.41 / 20.51 | **36.29 / 39.40** |
| Within-person daily TAR>250 SD, percentage points | 8.25 | 1.41 / 1.92 | 4.78 / 5.83 |
| Daily-mean lag-1 | 0.193 | 0.040 / −0.001 | 0.214 / 0.184 |
| Grouped daily-summary classifier AUC | Chance ideally near 0.5 | 0.848 / 0.851 | **0.670 / 0.688** |

**The remaining broad-gate failure is five-minute roughness:** 2.70 mg/dL is
below this audit's real p10 of 2.87. But the passing medians still show bias:
the fitted cohort is too well controlled, CV sits near the lower edge, and
hypoglycemia/hyperglycemia remain less frequent than the real medians. Bolus
frequency is also slightly below the non-gate p10 band. Raw-window and embedding
coverage have not been established by the three-feature daily classifier.

The policy-only control is deliberately not usable data. It shows that copying
observed dose budgets into the old physiological responses can cause excessive
simulated lows, constraint repairs and rescue feeding. Its CV passing the band
does not rescue its overall realism. The fitted response changes remove much
of that mismatch; this supports fitting physiology and therapy together.

Relative to v1 feedback, basal share improves from roughly 75% to 51%, pulse
frequency falls from roughly 173–179/day to 4.8/day, and daily-mean SD rises from
7.5–8.3 to 16.6–17.1 mg/dL. These cross-version changes include several coupled
design changes; only the two V2 arms share their exact experiment inputs.

Per-metric sample counts are retained in the JSON. Missing food logging or too
few eligible meals can make those denominators differ; records were not removed
on the basis of their outcomes.

## Numerical and time-period limits

Numerical qualification still requires all states finite/nonnegative,
no more than 0.1% Q1 RK-stage repairs and no more than 1% CGM clipping per record,
including warmup. **Only 25/32 records pass in both calendars (78.1%).** This
long-run check is distinct from the short intervention challenges, where
32/32 meal and 31/32 insulin trajectories qualified numerically.
One fitted record has negative hidden states in calendar 1. Maximum individual
Q1 repair fractions are 0.899% / 1.089%, despite median repair fractions of zero.
The flagged records include both high-glucose clipping and one low-glucose
case. No failing records were discarded to improve the aggregate score.

On weeks 3–4 of the calibration people, the fitted simulator passes **7/9**
checks and numerically qualifies **14/16** records. CV and five-minute change
fail. Within-person daily-mean SD is 17.12 versus 18.63 mg/dL real, but
between-person spread is 29.17 versus 15.29. This is a distribution check using
independent generated calendars, **not** a retrospective event replay or a
past-only forecasting result. The apparent main-audit improvement therefore
does not establish consistent transfer across time and populations.

## Controlled body-template transfer check

The first 16 generated records use the template/profile pairings encountered
during fitting. The next 16 reuse the fitted clinical-profile multipliers with
different template bodies. In the normal calendars, their between-person spread
is 44.70 / 48.68 mg/dL, while the fitted-template half is 25.71 / 27.09, close to
the main real reference's 26.04. Different event draws could also contribute,
so a controlled diagnostic duplicates each profile's **actual meals, logged
meals, planned meal doses and sensor errors** onto its other template.

The diagnostic reconstructs the original first-half CGM exactly (maximum error
zero), then finds:

- Between-person spread: **25.71** on fitted pairings versus **50.60 mg/dL** on
  the alternative templates under identical exogenous context.
- Median absolute difference in the paired records' mean glucose:
  **41.41 mg/dL** across 16 profiles.

Thus equal basal equilibrium and the same relative parameter multipliers do
not preserve dynamic response across body templates. The changed system includes
the body and its derived correction/insulin-memory settings; this diagnostic
does not isolate one coefficient. It does rule out different meal/noise draws
as the explanation for this particular contrast.

The next population model must treat **body template, response parameters and
clinical treatment as a joint configuration**. Randomly swapping a template
after fitting a profile is not a validated way to obtain a new person.
Diagnostic implementation:
[diagnostics_v2.py](../../../src/synthetic/hovorka_hybrid/diagnostics_v2.py).

## Variability and useful-data potential

The fitted model now reaches **78–80% of real within-person daily-mean SD**
without physiological parameter drift or extra sensor noise. Its daily lag is
also close to the reference. This is encouraging evidence that therapy and
response calibration can recover a useful part of the missing variability.
Daily hyperglycemic-time spread remains only 58–71% of real, however, and
between-person spread is 139–151% of real.

Matched second-calendar ratios are 1.069 for policy-only and 0.993 for fitted
responses; 13/32 and 7/32 respectively exceed the exploratory 1.25 point rule.
These comparisons have equal sample sizes but no confidence-bound qualification.
They neither create new body identities nor set a mathematical useful-day
ceiling. The 25 computationally passing records are not 25 established
independent physiologies: there are still only 16 clinical profiles and 20
template bodies.

**Potential is stronger than after v1, but useful corpus size remains unknown.**
The experiment has not tested real-person forecasting gains, precision/coverage
in temporal embeddings, or realistic long-term changes. Forecast pretraining
and bulk generation remain stopped.

## Next work suggested by the evidence

1. Fit and qualify each **joint body/profile/response configuration**, rather
   than transferring relative multipliers across templates. Test constraints
   across multiple calibration calendars and large-meal/delayed-dose challenges
   to catch the rare failures missed by a 14-day fit.
2. Replace weakly constrained profile point estimates with uncertainty over
   response-equivalent configurations. Keep missing actual food and dose-purpose
   uncertainty explicit; eight profiles already admit several near-tied fits.
3. Reassess population hierarchy and treatment timing before adding slow
   physiology. Estimate observation error separately if five-minute smoothness
   remains a problem; a small noise adjustment would not resolve the present
   population-transfer and numerical failures.

This iteration performed the fixed grid, paired audit and no-refit diagnostic;
it did not retune parameters after seeing the development-audit outcomes.

## Reproduction and verification

```powershell
uv run --no-sync --with numba python -m synthetic.hovorka_hybrid.screen_v2
uv run --no-sync --with numba python -m synthetic.hovorka_hybrid.diagnostics_v2
```

Completed output directories cannot be overwritten by `screen_v2`; use
`--output` with a new location for a reproduction. Data and per-calendar results
are under `data/output/hovorka_hybrid_v2/`. The manifest, selection objective,
all candidate discrepancies, rejected constraint cases, body assignments,
calibration/audit IDs and assumptions are preserved in the frozen JSON here.

**19 focused tests passed**, including existing integration checks plus exact
bounded-food normalization, empirical-dose fitting restricted to the first
14 days, dose quantization and cooldowns, meal mass accounting, unchanged
fasting equilibrium, RK4 agreement/half-step accuracy and future-input causality.
The controlled diagnostic also reconstructed frozen CGM outputs exactly.
