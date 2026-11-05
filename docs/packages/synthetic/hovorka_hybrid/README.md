# Extended-Hovorka hybrid composition experiments

The current realism-first yearly delivery is coordinated by
`synthetic.yearly_corpus`, with two Hovorka files totaling 72,267,840 retained
rows. Similar body types are allowed; rejected periods are preserved as gaps.
See [the delivery report](../../../synthetic/YEARLY_INTERMEDIATE_DATASETS.md)
for all four datasets, local quality rules and audits. Earlier experiment and
strict-separation results below remain frozen evidence.

V3 is the frozen population baseline: `population.py` fits complete joint
template/profile configurations on two calibration calendars, preserves equal
profile quotas and audits 60-day stays. `qualify_population.py` provides a
no-refit third-calendar check. V1/V2 below remain frozen baselines.

```powershell
uv run --no-sync --with numba python -m synthetic.hovorka_hybrid.population
uv run --no-sync --with numba python -m synthetic.hovorka_hybrid.qualify_population
```

Default V3 output is `data/output/hovorka_hybrid_v3/`. Source/cache hashes and
upstream commit protect checkpoint resume. The grid expands the same three
response axes; it does not add organs or physiological drift. Record-local
random streams preserve existing inputs when the pool grows. Selected clinical
profiles remain equally represented before the audit; all numerical failures
and post-rejection composition changes are reported.

The completed main pool has 80 records and passes 8/9 broad checks. Fifty-six
records survive three 60-day calendars, but one clinical context has no survivor
and full-day shapes remain mismatched. Current output is not qualified for
pretraining. See `docs/synthetic/hovorka_hybrid/JOINT_POPULATION_RESULTS.md` for
the numerical-size distinction, coverage diagnostics and next steps.

The V2 follow-up is `calibrated.py` / `screen_v2.py`: empirical treatment
budgets, discrete corrections and constrained meal-response calibration. The
original `model.py` / `screen.py` and first results remain frozen as v1.

```powershell
uv run --no-sync --with numba python -m pytest tests/test_hovorka_calibrated.py tests/test_hovorka_hybrid.py -q -p no:cacheprovider
uv run --no-sync --with numba python -m synthetic.hovorka_hybrid.screen_v2
```

V2 fits only the first 14 days of 16 calibration people. It considers 12
combinations of peripheral insulin gain (0.25/0.5/1), insulin absorption time
(0.6/1) and meal appearance time (0.6/1), relative to the v1 anchored templates.
Hepatic insulin gain and assigned basal are held fixed; endogenous production
is solved through the upstream derivative to preserve the fasting equilibrium.
Feasibility includes a 0.2–5 relative EGP guardrail. These are exploratory
constraints, not established physiological parameter bounds.

Selection uses a fixed robust discrepancy over glucose, treatment, meal-rise
and daily-spread summaries, with weak shrinkage toward the cohort's best grid
point. It is distribution matching, not a converged posterior or demonstrated
parameter identification. Near-tied candidates and boundary choices are
recorded. A later-week check uses weeks 3–4 of calibration people; it compares
distributions of independent synthetic calendars and is not a forecast test.

The audit compares the new treatment policy on unchanged anchored bodies
(`policy_only`) with the same policy using fitted response axes
(`calibrated_core`). Clinical food, logging, planned meal doses and sensor error
are paired. Insulin-response and on-board estimates depend on the chosen core,
so this is a comparison of coupled response/policy systems. Physiological
drift remains absent and the sensor hypothesis remains unchanged.

Defaults preserve v1's 32 template assignments, two calendars, 45 scored days
and seven-day burn-in. Output is `data/output/hovorka_hybrid_v2/`; completed
experiments cannot be overwritten. Results and limitations are recorded in
`docs/synthetic/hovorka_hybrid/CALIBRATED_RESULTS.md`.

The completed V2 audit passes 8/9 broad medians in both calendars, but only
25/32 records qualify numerically in both and population transfer remains poor.
Run the frozen same-input transfer diagnostic with
`python -m synthetic.hovorka_hybrid.diagnostics_v2` in the same optional-numba
environment. It does not refit any parameters. Do not use current output for
bulk pretraining; the next fitting unit must be the joint template/profile/
response configuration.

## Frozen v1 experiment

This is the primary experimental backbone selected on 2026-10-27. It starts
from the existing external py-mgipsim integration, separately from the failed
finite-ABC/drift pilot in `../py_mgipsim/`. No upstream physiological source is
vendored. The explicit checkout and its GPL-3.0 provenance are recorded per run.

The first question is whether a better coupled body/clinical-policy foundation
can generate stable and realistic T1 trajectories **before adding physiological
drift or additional organ models**. Nothing in this folder is qualified for
large-scale pretraining yet.

## First design

- Keep complete bundled bodies; jointly scale their three insulin-action gains
  to make the assigned real-calibration basal consistent with the upstream
  fasting equilibrium at 6 mmol/L. This is a transparent reparameterization,
  not a real-data posterior or proof of person-specific physiology.
- Fit clinical basal, logged-carbohydrate budgets, a provisional policy target
  and day-level carbohydrate variability from the first 14 days of the frozen
  16 calibration people. The 64 development-audit people do not enter fitting.
- Separate actual intake from logged intake. For profiles below 60 logged g/day,
  use the better-logged calibration profiles' median intake as an explicit,
  unvalidated hypothesis. Preserve the lower expected logging rate, including
  zero diaries. Do not simulate fasting merely because meals were not recorded.
- Generate three stochastic meals/day, imperfect meal doses and a fitted,
  bounded AR process for **meal budgets**. Physiological parameters remain fixed;
  the assumed sensitivity/action-time drift from the previous pilot is absent.
- Pair a fixed-basal arm with a feedback-basal arm, sharing bodies, actual meals,
  planned meal doses and sensor errors. Both permit low-glucose rescue events.
  Feedback uses only current/past CGM and delivered-dose history. Extra controller
  insulin is delivered and recorded as pulses; no future observations are read.
- Use resting activity initially and a separate AR sensor process. Controller,
  food/logging, sensor and dose-error settings are stated assumptions, not
  validated representations of commercial pumps or patient decisions.

The run checks equilibrium, noise-free meal/insulin directions, comparison with
the prior RK4 solver, half-minute integration, all-state validity, upstream Q1
repairs and sensor clipping. It audits nine broad realism metrics, hierarchy of
daily variation, grouped day-summary classifier separation, matched-size
calendar/coverage comparisons and near-duplicate days. Marginal passes do not
establish causal accuracy or forecasting usefulness.

## Reproduce

From the repository root:

```powershell
uv run --no-sync --with numba python -m pytest tests/test_hovorka_hybrid.py -q -p no:cacheprovider
uv run --no-sync --with numba python -m synthetic.hovorka_hybrid.screen
```

Defaults: 32 composed records; two independent calendars; 45 scored days after
seven burn-in days; two policy arms; 829,440 scored rows per arm. The random
seed is 20261028 (an arbitrary seed, not the run date). The existing cache is
`data/cache/hovorka_posterior_real_v1.parquet`; the upstream checkout is
`data/cache/py-mgipsim`; outputs go to `data/output/hovorka_hybrid_v1/`.

`manifest.json` freezes assumptions, calibration/audit IDs, profile fits,
template assignments, sensitivity rescaling and numerical challenges before
policy-arm audit results. Each calendar saves a canonical parquet, JSON result
and realism table; `result.json` combines the evidence. The same 64-person audit
has informed earlier exploration, so it is not a fresh final holdout.

The clinical profiles number only 16 and bodies come from only 20 templates.
Two calendars and 32 composed records do not establish 32 independent new body
types. No row-capacity ceiling or forecasting benefit is inferred from prefix
coverage or parameter counts. AI-ready groups remain a separate auxiliary
reference; their easier distributions cannot qualify this T1 generator.

Results and the decision for the next step belong in
`docs/synthetic/hovorka_hybrid/FIRST_RESULTS.md`.

## V4 food and life-process experiment

`life.py` separates physical food, perceived counts, reported units and dosing;
fits stochastic meal counts/timing from calibration diaries; and uses the
upstream fast/slow gut inputs. `screen_life.py` fits hypotheses on two calibration
calendars and audits two independent 60-day calendars. Optional `--refine-from`
retains feasible prior fits unchanged and refits insulin timing only for failed
calibration pairings. Completed output directories cannot be overwritten.

V4 is an experimental branch, not the default or a promotion over V3. Its refined
48-record cohort passes only 7/9 broad realism checks and has 33 common numerical
survivors. Unverified carbohydrate recording scales are hypotheses; source data
is never corrected automatically. Results, limitations and reproduction commands
are in `docs/synthetic/hovorka_hybrid/LIFE_PROCESS_RESULTS.md`.

## V5 controlled meal challenges

`ablation.py` replays V3, then tests timing and meal structure on all 80 original
configurations, preserving daily food budgets and sensor streams. `refit_timing.py`
uses the existing response grid and two-calendar calibration objective for the
timing arm, with hard feasibility and equal-profile quotas. It exercises the
optional `input_transform` hook in `population.fit_batch`; its default preserves
the original V3 fitting behavior. Completed output folders cannot be overwritten.

V5 is not promoted: refitting recovers some stability, but retains fewer numerical
survivors than V3 on matched pairings and does not fix movement or shape coverage.
Results and commands are in `docs/synthetic/hovorka_hybrid/MEAL_ABLATION_RESULTS.md`.

## V6 observation and gut-route separation

`observation.py` fits conditional multi-lag signal/sensor decompositions on the
first calibration week, with a second week and longer lags reserved as diagnostics.
It replays V3 and tests the fitted sensor process using identical standardized
innovations. `--fast-route` instead tests the existing 40% fast / 60% slow meal
input with the original V3 sensor. Food budgets, body parameters and policies
stay fixed; controller actions can respond to changed observations/physiology.

The sensor fit is unstable and is not adopted. The fast route is a promising
component, but meal-rise overshoot and incomplete shape coverage prevent
promotion. See `docs/synthetic/hovorka_hybrid/OBSERVATION_AND_GUT_RESULTS.md`.

## V7 continuous-year stress harness

`year_probe.py` freezes four previously passing, distinct body/clinical contexts,
runs 16 shorter preflights, then stationary/trend 365-day trajectories. A shared
analytic yearly driver affects declared physiological and input coefficients;
there are no monthly state resets, direct CGM offsets or noise changes.
`make_integrator_v2(..., track_daily=True)` adds daily repair, invalid-state,
clipping and rescue counts; its default nine-output interface is unchanged.

The weak trend fails the second-calendar preflight and remains an annual stress
test. Whole-year numerical passes hide local failures; no 365-day useful stay
is qualified. See `docs/synthetic/hovorka_hybrid/YEAR_PROBE_RESULTS.md`.

## V8 thirty-day user capacity

`user_capacity.py` measures eight food-calendar replicates per clinical anchor,
then screens nested local physiological candidates on two calendars. Optional
`--clinical-axes` couples insulin requirement, basal/sensitivity, food and dosing;
`--per-parent 256 --extend-from ...` extends the same candidate prefix to 4,096
without repeating completed simulations or changing thresholds. Source and
clinical support remain explicit; annual drift and noise inflation are absent.

`capacity_analysis.py` solves the sampled distance-conflict packing problem and
adds sufficient population-median/variation constraints. `confirm_capacity.py`
checks the frozen optimized subset on a fresh calendar; `--repeat-confirmed`
checks survivors unchanged once more, and `--anchor-control` verifies local
parent-relative changes. Failed users are not replaced.

The dense selection reaches 17 candidates but falls to three over two fresh
calendars; the final cohort fails realism/coverage. This is not a qualified large
synthetic population or proof of a universal three-user limit. Protocols,
capacity definitions, commands and final artifacts are in
`docs/synthetic/hovorka_hybrid/USER_CAPACITY_RESULTS.md`.
