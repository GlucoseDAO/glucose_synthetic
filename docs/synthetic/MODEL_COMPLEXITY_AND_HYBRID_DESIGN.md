# Model complexity, realism and the design of an explainable generator

Date: 2026-10-27. Research synthesis of the experiments already run, followed by
a proposed design. This report does not qualify a new generator or change the
active forecasting contract in [PLAN.md](PLAN.md).

## Conclusion

**We have enough mathematical and engineering parts to build a serious
prototype. We do not yet have enough validated population, behavior and
longitudinal structure to claim a useful train-sized corpus.** The most useful
next investment is a better calibrated *system around one physiological core*,
rather than combining every available equation.

My working theory is that useful diversity depends on distinguishable causal
responses, realistic changes within a person, and their joint distribution with
treatment and observation. Parameter count is only an opportunity to represent
these things. Unsupported parameters can instead produce compensating fits,
unstable trajectories or noise. A compact model with correctly fitted stochastic
inputs could outperform a much larger model with independent literature priors.
The current experiments support this direction, but do not identify an optimal
number of states or parameters.

## What the experiments actually show

Here “realism gate” means nine broad median-in-real-band checks, not complete
distributional realism. References and cohort sizes differ between screens;
these are not controlled comparisons of equation count. States are dynamic
memory variables; parameters are constants or coefficients. They must not be
counted interchangeably.

| Model or configuration | Complexity actually examined | Result relevant to realism and variability |
|---|---|---|
| S2008 / simglucose v1–v4 | 13 ODE states, 30 packaged bodies; seven named jitter parameters but six independent random directions because two gastric rates move together | v1 passed 7/9, missing carbohydrates and time above 250; v2 passed 8/9; v3/v4 passed 9/9 broad checks. v4 nevertheless had within-person daily-mean SD 8.0 versus 20.9 mg/dL real, and daily lag-1 −0.18 versus 0.28. Between-person spread was close. Its usual physiological jitter was weaker than a new meal calendar. |
| S2008 v5 | Same body equations, with slow day/context processes | A 16-person, 36-day probe passed 9/9 and raised within-person SD to 15.8 and lag-1 to 0.34. Improvement came without a larger organ model. Time-above-250 daily variability remained only 53% of real. An eight-person long probe underlies the current working 30-day horizon. |
| S2008 v6 | Same core, stronger annual/context structure | Four year-long people reached within-person SD 20.6 and lag-1 0.25, but failed time in range and meal rise. Matching variability alone damaged other realism. |
| Stock py-mgipsim extended Hovorka | 16 states, 35 supplied parameter fields; 17 vary across 20 bodies | Parameter-matrix rank 12 and participation ratio 5.85 became challenge-response participation ratio 2.54. Free-living output passed 7/9; within-person spread was 1.67 times the broad real reference. Many nominal parameters produced few dominant response directions. |
| Hovorka–Deichmann | 18 states; 25 varying numeric fields among 45 audited fields; prior participation ratio 23.8 | Two six-person, 14-day cohorts: defaults passed 3/9; post-hoc settings reached 8/9. Lower sensor noise repaired five-minute roughness but exposed insufficient CV. Broad independent priors did not establish a realistic population. |
| Joint-particle Hovorka pilot | Four jointly weighted physiological axes plus assumed daily sensitivity/action-time drift | 47/512 calibration particles were valid; six of 16 calibration people had none. Eighty sampled people used only 13 distinct particles. Drift-on passed 2/9, with within-person SD 106.3 versus 21.1 real and numerical acceptance 5/80 in the first calendar. |
| Same Hovorka pilot, drift disabled | Identical bodies, events and sensor seed; daily parameter drift removed | Numerical acceptance improved to 63/80, within-person SD fell to 19.4 and realism reached 4/9. Between-person SD remained 80.8 versus 25.6 real. This isolates damage from the assumed drift, while leaving population/policy problems unresolved. |
| ReplayBG multi-meal pilot | 21 states, many of them parallel gut/insulin memory compartments; fitted coefficient count depends on observed meal classes | Thirteen finite fits, but no optimization reported convergence within the bounded budget. Two 45-day calendars passed 5/9. Within-person SD was 4.81 versus 21.14 real, despite between-person SD 23.14 versus 25.55. It was stable at the observed output but too regular. |
| Roy–Parker exercise | Seven-state local short-bout component | Ordered exercise responses and recovery in artificial challenges. Prolonged glycogen depletion was not implemented; no real exercise-event or population audit. |
| Roy–Parker FFA | Six-state local infusion example | Removing FFA feedback changed one artificial glucose trajectory by up to 51.6 mg/dL. Sensitivity is demonstrated; real-world validity and identifiable FFA variation are not. |
| E-DES | Isolated gastric-emptying/gut component, not the full T1D model | A 50 g challenge conserved absorbed mass and produced an interpretable absorption curve. No local whole-body or population realism result. |
| Wang–Li–Kuang | Two-variable delayed core, with illustrative direct plasma inputs | Delay and step-size challenges were finite. No fitted T1D population, subcutaneous delivery, sensor or free-living audit. A delay system's history is additional memory despite its small variable count. |

Local evidence: [S2008 version comparison](DISTRIBUTION.md),
[S2008 variability](VARIABILITY.md), [long stays](LONG_STAY.md),
[capacity synthesis](../research/model_capacity/REPORT.md),
[stock Hovorka](PY_MGIPSIM_CAPACITY.md),
[Hovorka–Deichmann](HOVORKA_DEICHMANN_CAPACITY.md),
[joint-particle pilot and ablation](HOVORKA_POSTERIOR_CAPACITY.md), and
[ReplayBG/component screens](MECHANISTIC_MODEL_SCREENS.md).

The small mathematical input-channel experiment also belongs in this inventory,
although it was not a new population generator: past-aligned model channels
improved a tree's mean MARD by 0.025, below the declared 0.03 bar.
[Feature screen](FEATURES_v1.md). One especially useful observation from the
generator comparisons is that v4 changed the basal/bolus ledger while preserving
v3's minute-by-minute delivered insulin and glucose. Recorded-channel realism
can therefore change without any new body equations or glucose diversity.

Sorensen and AIDA were reviewed, not locally tested as complete generators.
OHSU and S2017 are reference/donor directions, not additional local population
results. Sorensen's published 22-equation, 135-parameter formulation therefore
cannot be placed on a measured complexity-versus-realism curve here. Its
published T1D comparison also required adaptation; agreement between simulators
is not real-person validation.
[Primary comparison](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0257789).

## A theory of useful complexity

### There are several different budgets

1. **State complexity:** compartments and delays retain the effect of past meals
   and insulin. More states can improve timing without adding patient variation.
2. **Parameter complexity:** independently adjustable coefficients permit
   heterogeneity, but only if their joint values describe plausible people.
3. **Observable complexity:** how many meaningfully different response shapes
   remain after feedback, observation noise and parameter compensation.
4. **Temporal complexity:** person traits, within-day rhythms, day-to-day changes
   and occasional episodes have different timescales and dependencies.
5. **Behavior and measurement complexity:** treatment policies, logging and sensor
   processes shape the recorded data as much as the body equations do.

For a response fingerprint Φ, a useful local diagnostic is
`J = ∂Φ / ∂log(θ)`, scaled by relevant real/same-body variation. Nearly parallel
columns describe compensating parameters; tiny columns describe invisible
changes. Challenge ensembles should include both common and unusual conditions,
because a parameter invisible during fasting can matter after a meal. This is
a local sensitivity diagnostic, not a formula converting rank into people or
rows. Profile likelihood and held-out prediction can test whether parameters
are actually constrained by available measurements.
[Identifiability methods](https://doi.org/10.1093/bioinformatics/btp358).

The py-mgipsim compression is a concrete example. Its participation ratios are
geometry estimates on just 20 bodies, not universal dimensions of Hovorka.
Likewise, six weak jitter directions do not prove that six *well identified*
response axes would be insufficient.

### Variability must be in the right place

For a daily feature Y and person identity I,
`Var(Y) = Var(E[Y | I]) + E[Var(Y | I)]`.
Correct pooled variance can hide the wrong split between people and days.
ReplayBG and S2008 v4 roughly reproduced between-person spread while missing
within-person spread. Sensor noise can increase CV without supplying realistic
multi-day changes; Deichmann's tuning illustrates that trade-off. Large latent
drift can create both variation and physiologically invalid states; the paired
Hovorka ablation is our strongest evidence for this failure mode.

My hypothesis is a practical optimum: add complexity where a reproducible
conditional mismatch requires it, then fit and validate that addition. Beyond
what the data constrain, more freedom increases uncertainty and failure risk.
This is not a measured universal inverted-U curve. The experiments differ in
fitting quality, controller, sensor and cohort, so a regression of score against
parameter count would be misleading.

Named physiological states help explainability only when their role and
uncertainty are honest. An unobserved “FFA state” that can absorb any residual
error is not a demonstrated biological explanation. Conversely, a transparent
statistical model for meals or bounded daily change is compatible with an
explainable mathematical generator; it does not require a neural generator.

### The body and treatment cannot be fitted independently without consequences

Insulin in observational records is a response to glucose, food and human or
device decisions. A fitted body can compensate for a missing meal or incorrect
policy by changing sensitivity or production. A controller can also hide body
differences by delivering different doses to maintain similar glucose.
Therefore compare *joint glucose–dose–meal responses*, not glucose alone, and
distinguish predicted response from correctness of individual hidden parameters.
The current weak particle approximation and unconverged ReplayBG fits do not
establish an upper limit on their underlying physiological cores.

## What “enough data” should mean

The target has **132,772,529 rows and 37 columns**. Current generators principally
vary CGM, basal, bolus and carbohydrates; row parity would not reproduce all
37 channels. Recent Hovorka/ReplayBG audits also cover a relatively complete
pump-record subset, not every study and therapy population in the target.
At 288 five-minute rows per day, hypothetical size requirements are:

| Qualified days per generated record | Records needed for full row count | Records needed for 10% of row count |
|---:|---:|---:|
| 30 | 15,368 | 1,537 |
| 90 | 5,123 | 513 |
| 365 | 1,264 | 127 |

These are arithmetic scenarios, **not required numbers of independent metabolic
identities**. They assume complete five-minute records and say nothing about
quality. New calendars can supply additional conditional training examples
without becoming new people.

An important correction to the interpretation of older notes: prefix-to-tail
distribution distance reaching a sampling floor does **not** prove that later
days contain no training information. Independent draws from a two-parameter
Gaussian retain value for estimating its mean after their distribution looks
stationary: the sample-mean variance still falls as `σ²/n`. Similarly, a finite
physiological model can generate more useful samples without inventing new
organs or continuously drifting into new people.

The current 14/30-day horizons and 120–180 S2008 body-policy cells remain useful
conservative engineering limits for the existing experiment plan. They are not
mathematical upper bounds on useful sample count. Prefix/tail tests should use
sample-size-matched real-versus-real baselines; second-calendar comparisons must
also match sample sizes. The earlier unequal-size calendar results have already
been corrected: stock Hovorka gives 9/20 and the particle pilot 42/80 above the
point threshold, without the required confidence-bound qualification.
[Stock correction](PY_MGIPSIM_FREE_LIVING_MATCHED.json),
[particle-pilot correction](HOVORKA_MATCHED_CALENDARS.json).

We need three separate answers: **coverage** of realistic response regimes,
**effective sample size** for specified features/tasks, and **forecasting
benefit** as generation grows. More sensor noise, numerical chaos or a repeating
annual sine does not establish these. Nor should we require every additional
useful day to define a new distribution. Compare learning curves with equally
correlated real data and update-matched repeated-real controls.

No tested configuration has established train-sized utility. W41 synthetic
pretraining did not clear the project's 0.03 MARD improvement bar; its pretrained
CITRAS setup does not settle the proposed scratch-model experiment.
[Utility evidence and controls](PLAN.md).

## Proposed model: one body, a fitted life around it

Build a hierarchical stochastic mechanistic simulator with three timescales:
minute-scale physiological memory, day/week physiological and treatment state,
and persistent person traits. Begin with **one** core; compare Hovorka and
ReplayBG under the same event, policy and sensor harness, keeping S2008 as the
baseline. Do not select the core solely by today's confounded marginal scores.

```mermaid
flowchart LR
    P[Joint person traits] --> B[Physiological core]
    Z[Bounded slow states] --> B
    E[Meals and activity] --> B
    B --> S[CGM and missingness]
    S --> C[Therapy using past observations]
    P --> C
    C --> B
    E --> L[Event logging]
    C --> L
    S --> D[Recorded channels]
    L --> D
```

**Person layer.** Fit a joint population over a small set of observable response
combinations: insulin effect, action timing, meal appearance and basal glucose
balance, together with clinical therapy settings. A starting research budget of
roughly 6–10 varying combinations and 2–3 slow states is reasonable to test,
not an experimentally established optimum. Freeze poorly identified constants
or propagate constrained uncertainty; do not turn every literature range into
an independent person axis. Statistical posterior fitting is a calibration
method, not an ML generator.

**Slow layer.** Use bounded mean-reverting changes and explicit episodes with
fitted durations and recovery, rather than unconstrained daily parameter
multipliers. Infer amplitudes, covariance and timescales from repeated real
weeks. Couple changes to the core consistently, preserving plausible fluxes and
stable fasting equilibria; do not overwrite glucose to force a desired mean.
Maintain continuous compartments between days. If illness, activity and site
effects cannot be separated from available observations, initially model an
aggregate effective-demand state and label that uncertainty honestly. Treatment
adaptation must be modeled alongside changing demand.

**Life and observation layers.** Sample meals, missed/delayed doses, rescue
actions and treatment modes from transparent conditional processes. Distinguish
actual consumption, perceived carbohydrate count and recorded carbohydrates;
distinguish commanded and delivered insulin when modeling site effects.
Separate sensor noise, calibration drift and missingness from plasma physiology.
Every component needs explicit units and timing. A simulated policy may react
to current and past observations; a forecaster receives only the project's
past-only recorded channels, never hidden future events or future doses.

### Which parts are ready?

| Part | Available now | What remains before crediting useful data |
|---|---|---|
| Core, numerical harness, parquet contract | S2008 and extended Hovorka integration; ReplayBG pilot; existing realism/variability tools | Common interfaces, matched comparisons, stable initialization, full hidden-state/repair audit and upstream integration rights |
| Meal appearance and insulin memory | Existing UVA/Hovorka/ReplayBG components; isolated E-DES absorption test | Select or replace modules through held-out response tests; do not sum alternative gut models and double-count a meal |
| Slow state and therapy scaffolding | v5 context processes, failed Hovorka drift experiment, existing behavior policies | Empirical joint calibration, stable bounded coupling and realistic logging/controller adaptation |
| Exercise | Extended Hovorka/Deichmann mechanisms and local Roy–Parker short-bout probe | Real proxy mapping and event validation; workout intensity occurs in only 219 rows and heart rate in about 0.66% of the target file |
| Liver/counterregulation and delay alternatives | Sorensen/AIDA concepts; Wang delay probe | Runnable adaptations and evidence that they fix a specific residual mismatch; compartment delays and explicit delays are alternative representations |
| FFA feedback | Equation-level Roy–Parker example | Independent observations or strong external constraints; the target file has no FFA channel. Defer it initially |
| Validated population and large-corpus utility | Partial inference code and measurement infrastructure | Adequate posterior support, new final holdouts, calibrated multi-week variation and a positive forecasting dose-response. These are the principal missing parts |

Thus we have sufficient *parts for construction*, but several attractive donors
are only hypotheses. A hybrid should grow by replacing or adding one justified
mechanism at a time. A complete union of these models would duplicate insulin,
meal and liver effects and make calibration harder.

## Different angles worth exploiting

**Build a calibration factory before a bigger body.** Standardized fasting,
meal, insulin and recovery challenges can expose which candidate modules make
different predictions. Test those predictions against relevant held-out records
where possible. This is offline experiment design: improve information about
the model rather than inflate its parameter count.

**Use multiple cores as uncertainty checks.** Agreement of independently
calibrated cores on a scenario can increase confidence; disagreement identifies
where we need evidence. Arbitrarily mixing cores does not create new biological
people. Distinct validated mechanisms could eventually define explicit model
classes with their own uncertainty and weights.

**Prefer useful coverage over indiscriminate volume.** A scenario library of
plausible person–policy–event combinations may help post-meal or hypoglycemia
forecasting before a globally realistic corpus is possible. Rare-event sampling
should carry known weights; audit natural prevalence separately. Multiplying
all parameter ranges into a Cartesian grid would generate impossible
combinations, not guaranteed capacity.

**Treat long-term change as adaptation, not novelty injection.** A changing
insulin requirement followed by a changing treatment setting could produce
realistic transitions that neither stationary bodies nor arbitrary sensitivity
drift reproduce. This is a promising explanation for some missing multi-week
variation, but must compete with sensor drift and logging changes as alternative
explanations.

## Brief construction plan

1. **Freeze evidence and fair comparisons.** Define calibration, development and
   fresh final-person partitions. The 64-person audit has already informed many
   exploratory decisions; it cannot now serve as untouched confirmation. Run
   Hovorka/ReplayBG with common events, policy, sensor and numerical criteria.
   Establish matched real-versus-real reference curves.
2. **Fit observable person variation first.** Use adequate optimization and
   posterior diagnostics, response sensitivity and held-week checks. Test
   parameter recovery on simulated cases with known truth. Report inference
   failures and their selection bias; a large number of draws from a collapsed
   approximation is not a larger population.
3. **Fit the life and slow layers together.** Start with minimal bounded states;
   compare no-drift, fitted-drift and policy-adaptation ablations. Require joint
   glucose/dose/meal realism, correct daily/weekly variance and persistence,
   plausible event recovery, and low solver repair/clipping. Add a donor module
   only when it resolves a reproducible conditional mismatch.
4. **Qualify a modest cohort before scaling.** Screen 500 candidate draws, then
   roughly 80–200 people for 60 days under paired calendars if early gates pass.
   Retain the existing proposed 80% challenge-yield screen, but also require
   long-run qualification and audit rejection bias. Use full distributions,
   tails, hierarchy, spectra, grouped real/synthetic classifiers and bidirectional
   embedding coverage; nine median checks alone are insufficient.
5. **Measure length and usefulness separately.** After that pilot passes, run
   pilot-scale scratch ConvTransformer controls with real-only, synthetic
   mixtures, repeated-real update controls and mechanism-destroying shuffles,
   following the past-only plan and >0.03 MARD materiality bar on real people,
   with critical-slice checks. In parallel, test 12–24 representative people for
   a year: measure matched calendar separation with uncertainty, conditional
   response coverage and effective sample sizes for specified features.
6. **Scale only while evidence improves.** Use qualified shards at about one
   million, then 5–10 million rows, checking both coverage and real-data learning
   curves. Attempt the full row count only if incremental samples retain
   measurable value. A smaller corpus that improves a needed real-data task is
   a successful outcome; a 132-million-row file alone is not.

The first build should therefore be a controlled calibration-and-composition
experiment, not another bulk generator run. The decisive question is whether a
small number of interpretable, correctly coupled sources of variation can
produce the real conditional responses and improve held-out forecasting.
