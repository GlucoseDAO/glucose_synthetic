# Mechanistic model screens and reusable components

Date: 2026-10-27. The aim is to find either a standalone mathematical generator
with meaningful capacity toward `train.parquet` or physiological components
worth testing later in a combined model. Only an independently validated
population and useful longitudinal horizon can support a capacity claim; more
seeds or a large file do not establish them. The target file has 132,772,529
rows. At a hypothetical 30 useful days per person, it requires 15,368 qualified
five-minute identities.

This is a **first screen**, not a complete seven-model real-data trial. The table
states the actual evidence level for each candidate. In particular, a numerical
component challenge does not establish real-world realism, population diversity,
or forecasting utility. No model here has established a train-sized useful
corpus.

| Candidate | Evidence obtained here | Decision for now | Component notes |
|---|---|---|---|
| Revised Sorensen | Authors' MATLAB implementation and paper inspected; no local whole-model simulation | Defer executable T1D adaptation and realism audit | Organ-specific liver/peripheral fluxes and glucagon; carefully test insulin and glucose mass balance |
| ReplayBG | Bounded real-fitted 13-person, two-calendar 45-day screen against 64 disjoint real people | No-go for scaling this pilot; useful model pieces remain candidates | Multi-meal compartments, interstitial lag, constrained personal parameter inference |
| Roy–Parker exercise | Controlled 45-minute numerical challenges, no real-event audit | Set aside as exercise component | Separate insulin removal, liver production and uptake; prolonged depletion remains unimplemented |
| Roy–Parker FFA | Controlled numerical infusion challenge, no real FFA audit | Set aside as exploratory component | Free-fatty-acid/insulin/glucose feedback; identifiability is a major concern |
| Lehmann–Deutsch / AIDA | Original model and software documentation inspected; no executable cohort audit | Lower-priority, deferred | Separate hepatic and peripheral sensitivity and insulin-type kinetics; educational 24h scenarios |
| E-DES | Isolated healthy-parameter gastric absorption numerically screened | Set aside gastric component; full T1D model untested | Weibull gastric emptying and first-order gut uptake |
| Wang–Li–Kuang delay model | Direct-infusion equation and numerical step-size challenge | Set aside as delay-system reference | Explicit liver and uptake delays; no validated patient population here |

## 1. Revised Sorensen

The authors' checkout at commit `1ad94954a708a4ae1f4415c494f94716ef2ff144`
contains MATLAB scripts and documentation, with no separate code license found.
The supplied BioSorSimo model adds gut absorption to the revised formulation but
does not itself supply the required T1D subcutaneous insulin-delivery setup.
MATLAB/Octave was not available on this machine. We did not claim a numerical
screen of this model or vendor its code.

The published comparison adds two subcutaneous insulin compartments, removes
endogenous insulin secretion, and adjusts sensitivity for T1D. Its original
T1D adaptation produced a 100-g oral-glucose peak of about 10 mmol/L versus
about 18 mmol/L for the Hovorka and UVA/Padova simulations; modifying several
parameters made the responses closer. That is **a comparison between models**,
not a held-out real-person validation. The same study found a recovery rebound
in one fitted challenge, but concludes that observational comparisons are
needed. [Authors' comparison](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0257789);
[authors' implementation](https://github.com/iasi-cnr/A-Revised-Sorensen-Model).

For later: prioritize the production/utilization and counterregulatory
components if numerical implementation and rights are resolved. More
physiological compartments are not automatically more identifiable from CGM.
No count of independent Sorensen people or useful days has been measured.

## 2. ReplayBG multi-meal pilot

The screen calls the upstream GPL-3.0 code at commit
`7b47b5c4b30eed8e3f6f5d40bb4756de154b0379` without copying that code into this
repository. It uses the upstream physiological equations and prior, one
dimensionless Nelder–Mead MAP start, and at most 1,500 objective evaluations per
person. This is a **bounded pilot**, not the package's 128-start MAP, a converged
posterior or an upstream-standard validation. All 13 finite optimizations hit
the evaluation limit without reporting convergence; 3/16 people lacked a meal
or bolus in the first fitting week.

Fitting used the first seven days of calibration people; behavior budgets came
from their first 14 days. Body weight was assumed to be 70 kg because the cached
cohort does not include weight. New calendars used three stochastic meals per
day, proportional open-loop meal dosing, fixed basal, and AR(1) sensor noise.
This wrapper lacks rescue actions, controller adaptation, unlogged meals and
fitted day-to-day states. The audit contains 64 different real people, already
used as an audit cohort in the earlier Hovorka research. It is held out from
this fit, not a fresh final audit for the whole project. Data are a relatively
complete pump-record subset. Glucose from audit people did not enter fitting.

Two 45-day calendars of 13 finite fits yielded **336,960 attempted rows**. The
first calendar passed **5/9** broad median-in-real-p10–p90 metrics: mean glucose,
five-minute absolute change, carbohydrate/day, daily insulin and meal rise.
CV, time in range, time below 70 and time above 250 missed. For example:

| Measure | Real audit median | ReplayBG pilot median |
|---|---:|---:|
| Mean glucose, mg/dL | 154.8 | 154.6 |
| CV, % | 34.5 | 13.3 |
| Time 70–180, % | 66.5 | 89.5 |
| Time below 70, % | 2.4 | 0.0 |
| Time above 250, % | 7.6 | 0.0 |
| Within-person daily-mean SD, mg/dL | 21.14 | 4.81 |
| Between-person daily-mean SD, mg/dL | 25.55 | 23.14 |

All generated plasma-glucose outputs were finite and positive; this does not
validate every hidden physiological state. Sensor clipping averaged 0.055% and
0.074% in the two calendars. A classifier trained on daily mean glucose and
time in two tails, with people held out, achieved **AUC 0.831**. The median
prefix-to-tail distance ratio reached 1.195 at 14 days and 1.143 at 21 days,
relative to the same-person sampling floor; the implementation's `useful_days`
field is 30 because it only credits checkpoints at or after 30. Neither result
qualifies days when realism has failed.

Matched-size second-calendar screening (six 10-day versus 10-day comparisons per
person, against a 10-versus-10 floor) gave a median ratio **0.985**; 2/13 reached
1.25. This lacks confidence bounds and physiological equivalence-class packing,
so no extra calendar is credited. There were no daily pairs under 5 mg/dL RMSE,
which does not prove useful novelty.

The limited fitting and policy can cause these misses; this result does **not**
show the ReplayBG equations themselves are incapable. Their clear meal-specific
compartments and physical parameter fitting are worth retaining for later
comparisons. The tiny fitted population, low daily variation and absent utility
test do not justify bulk generation. [Raw result](REPLAY_BG_SCREEN.json).

As a separate check, the same fitted parameters were replayed continuously
through the calibration people's second week, using their recorded treatments
but never resetting glucose to observed week-two values. Median person-level
replay MARD was **29.56% on the fitting week and 36.08% on the later week**; a
constant equal to the last recorded first-week glucose gave 32.82% on that later
week. This is a **retrospective treatment-conditioned replay**, not a past-only
forecast comparison: recorded insulin and meals throughout the second week are
inputs to the simulator. The incomplete optimization and unrecorded meals
limit attribution of this failure. [Held-week result](REPLAY_BG_HELD_WEEK.json).

## 3. Roy–Parker exercise

The local [challenge code](../../src/synthetic/roy_parker/challenges.py) uses
published nominal short-bout equations and parameters. A 45-minute input of 42
percentage points above basal oxygen uptake raised modeled exercise-induced
glucose production to 1.08 and uptake to 1.49 mg/kg/min; glucose decreased from
80.0 to 77.8 mg/dL at the end, then returned to approximately 80.0 mg/dL by 360
minutes. Rest remained exactly at equilibrium. Inputs of 22 and 62 percentage
points produced ordered responses. These are mathematical sanity checks, not
validation against actual people or a complete event-response distribution.

The prolonged-exercise glycogen-depletion/recovery portion is **not implemented
in this probe**, and activity is specified as oxygen consumption above basal,
not heart rate or steps. The original parameter fit relied on healthy exercise
data with a small T1D short-exercise comparison.
[Paper](https://journals.sagepub.com/doi/10.1177/193229680700100305),
[raw probe](ROY_PARKER_CHALLENGES.json).

Real-file availability limits fitting: `workout_intensity` is non-null in only
219 of 132,772,529 rows; heart rate is non-null in 869,631 rows (0.66%). These
are row counts, not counts of independent events, and do not provide direct
VO2 measurements. A future hybrid should validate measurable activity proxies
and exercise-specific held-out responses before using this component.

## 4. Roy–Parker free-fatty-acid model

The same local challenge code implements the six-state, nominal APMonitor
example attributed to Roy–Parker. With an illustrative direct insulin/glucose
infusion, the dynamic FFA coupling changed the glucose profile by up to **51.6
mg/dL** versus the same model with the coupling removed. The model stayed finite
and its no-input baseline was stationary. This shows sensitivity of this chosen
mathematical scenario; it does not establish the size of the effect in actual
people. The example is an IV-input model without a subcutaneous insulin or
free-living meal process. [Equations and example parameters](https://apmonitor.com/wiki/index.php/Apps/DiabeticGlucose),
[original article abstract](https://pubmed.ncbi.nlm.nih.gov/17109593/),
[raw probe](ROY_PARKER_CHALLENGES.json).

The real train file has no FFA channel. Thus FFA states and the coupling cannot
be directly calibrated or validated from this file alone. Keep as an optional
component only if independent FFA data or a strongly constrained estimate are
available; unobserved latent flexibility is not evidence of extra people.

## 5. Lehmann–Deutsch / AIDA

AIDA uses a physiological T1D model with hepatic and peripheral sensitivity,
renal excretion and precomputed insulin/carbohydrate absorption profiles. Its
published online implementation uses 15-minute steps, a 24-hour scenario and
40 preset virtual cases. Those 40 cases do not bound possible parameter values,
but they are the documented preset population, not evidence of thousands of
validated distinct bodies. The developers state that it is intended for
education and is not accurate enough for individual predictions. We did not
find a reproducible local implementation and did not test a generated cohort.
[Original model](https://pubmed.ncbi.nlm.nih.gov/1588781/),
[software and limitations](https://pmc.ncbi.nlm.nih.gov/articles/PMC3913388/).

Potential reusable features are separate hepatic/peripheral sensitivities and
insulin formulation kinetics, after assessing overlap with existing models and
confirming implementation rights. Interpolating 15-minute output to five-minute
rows would not itself establish five-minute dynamics.

## 6. E-DES

The [isolated meal probe](../../src/synthetic/mechanistic_components/edes_meal_challenge.py)
uses the original 2015 healthy-parameter Weibull gastric-emptying and gut
uptake equations. For 50 g, about 50.0 g reached the plasma-side uptake by 480
minutes, with 50% at 56 minutes and 90% at 132 minutes. This confirms numerical
mass accounting and shape in the chosen single-meal scenario, not T1D meal
validity. [Raw probe](EDES_MEAL_CHALLENGE.json).

The original six-equation model was fitted and validated on healthy oral-glucose
experiments. The developers report a T1D-adapted simulator, but its calibrated
T1D parameter population and runnable version were not established in this
screen. A separately published Julia implementation is a healthy/overweight/T2D
research adaptation, not proof of a ready T1D population. It would be incorrect
to label this isolated gut test a full E-DES realism or capacity result.
[Original paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC4604593/),
[developer status](https://diabetessimulator.wordpress.com/development/),
[later Julia implementation](https://github.com/blzserdos/edes_cgm).

## 7. Wang–Li–Kuang delay core

The [method-of-steps probe](../../src/synthetic/mechanistic_components/delay_challenge.py)
implements the published two-delay T1D core with illustrative direct plasma
glucose and insulin inputs. In one artificial infusion challenge, 5-minute
uptake and 15-minute liver delays changed glucose by up to **2.92 mg/dL** versus
zero delay. Halving the Euler step changed the output by at most **0.054 mg/dL**;
all values were finite. Baseline glucose was 236.6 mg/dL under the arbitrary
chosen basal-insulin condition. That number is **not a fitted patient**, and the
probe has no subcutaneous absorption, meal, interstitial sensor or calibrated
population. [Raw probe](WANG_DELAY_CHALLENGE.json),
[original model](https://pubmed.ncbi.nlm.nih.gov/17610909/),
[functions and parameter table](https://www.tandfonline.com/doi/pdf/10.1080/17513750802101927).

The component is useful for reasoning about discrete delays versus compartment
chains. There is no basis yet for converting this deterministic challenge
into realistic long records, and no forecast-utility result.

## Reproduction and checks

The same cached split is `data/cache/hovorka_posterior_real_v1.{json,parquet}`.
All output CSV/parquets are local experimental artifacts, not released training
cohorts. Run from the repository root:

```powershell
uv run --no-sync --with py-replay-bg python -m synthetic.replay_bg.screen --upstream data/cache/py_replay_bg --people 16 --days 45 --maxfev 1500 --output data/output/replay_bg_screen_v2
uv run --no-sync --with py-replay-bg python -m synthetic.replay_bg.held_week --run data/output/replay_bg_screen_v2 --upstream data/cache/py_replay_bg
uv run python -m synthetic.roy_parker.challenges
uv run python -m synthetic.mechanistic_components.edes_meal_challenge
uv run python -m synthetic.mechanistic_components.delay_challenge
```

The first experimental ReplayBG run was superseded after correcting labels on
empty meal bins; the bounded recipe and calibration/audit split did not change.
The reported result uses the corrected output. Second-calendar analysis was
also corrected to compare equal-sized samples; the earlier shared helper used
unequal sample sizes. The previous Hovorka result has been annotated and
reanalyzed without changing its no-go verdict. A fresh run of the original
stock py-mgipsim calendars corrected its threshold count from 1/20 to 9/20;
this is still a point estimate without confidence-bound qualification.

Sixteen focused tests pass, including unit conversion, meal labeling, matched
calendar sampling, numerical recovery, FFA coupling, meal mass accounting and
delay step-size comparison. Clinical realism and forecast utility are separate
tests; they are not implied by these software checks.
