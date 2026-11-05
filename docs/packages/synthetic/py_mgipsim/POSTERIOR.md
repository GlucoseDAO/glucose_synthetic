# Fitted Hovorka population pilot

`posterior.py` implements the next primary-route step in the capacity report:
a small **joint approximate posterior**, rather than independent scalar tuning
of the stock population. It is experimental and is not a qualified bulk backend.

```powershell
uv run --no-sync --with numba python -m synthetic.py_mgipsim.posterior `
  --upstream data/cache/py-mgipsim `
  --calibration-people 16 --audit-people 64 --particles 32 --patients 80 --days 60 `
  --selection-cache data/cache/hovorka_posterior_real_v1.parquet `
  --output data/output/hovorka_posterior_v1
```

The upstream checkout is external, GPL-3.0, and recorded by commit in the
result. No upstream model source is vendored. The optional numba environment
does not require changing the working project's dependency lockfile.

## What is inferred

Each calibration person receives 32 joint prior particles: a bundled joint
body and four log multipliers for insulin sensitivity (all three action gains
together), insulin absorption time, meal absorption time (fast and slow
together), and endogenous glucose production. Prior log SDs are 0.40, 0.25,
0.25, and 0.20. A finite likelihood-free importance sampler weights particles
by six summary discrepancies, with scales fixed before audit access. This
induces posterior dependence between the four axes and the clinical policy.
It does **not** implement the published Cambridge MCMC algorithm or establish
parameter identifiability.

Only the first two weeks enter parameter fitting: week 1 warms unobserved
compartments and week 2 supplies the summary likelihood. Weeks 3–4 supply a
conditional predictive diagnostic, without assimilating glucose. Other people
are reserved for the final realism and variability audit. Identities include
both source and ID. The selected real windows remain on the five-minute
calendar; missing CGM is retained, basal is causally forward-filled, and null
event bins are treated as unlogged events. Eligibility requires at least 80%
CGM overall and at least 200 observations per day. This selects a cleaner,
pump-treated subset, not the whole real population.

The generated free calendars use new meals/timing/dosing errors, with daily
mean carbohydrate and insulin budgets sampled jointly with each fitted physiological
particle. Recorded glucose never drives generated glucose. This is a simple
open-loop policy: it does not reproduce the actual closed-loop controllers
that generated much of the real treatment data. Unlogged meals and controller
feedback are important confounders of the fitted parameters.

Two correlated daily log states perturb sensitivity and insulin absorption
time, with stationary SDs 0.35/0.25, cross-correlation 0.4 and AR coefficient
0.7. These are **assumed hypotheses**, not estimates from these data. They
preserve state continuity across days. The independent observation layer is
an AR(1) error with SD 7 mg/dL and coefficient 0.85, clipped to the device
range 40–400 mg/dL. Clipping and upstream Q1 constraint repairs are counted.

## What the experiment measures

- The compiled one-minute RK4 driver must reproduce the existing model probe
  on a meal/insulin scenario to within 1e-7 mg/dL.
- Importance ESS and failed calibration fits expose prior coverage problems.
  Failed fits are reported, never replaced by a uniform posterior.
- Five hundred posterior candidate draws face matched noise-free fasting,
  meal and insulin challenges with numerical and response-sign checks. These
  draws are not credited as 500 distinct people.
- Eight posterior trajectories per calibration person check weeks 3–4.
- Two new 60-day calendars provide the nine-metric held-out-person smoke gate,
  person/day variability, prefix-to-tail saturation, same-body calendar
  separation and near-duplicate-day checks.
- A classifier uses daily mean glucose/TBR/TAR with entire people held out.
  This is only a low-dimensional classifier screen; it cannot qualify raw
  temporal or learned-embedding coverage.

`posterior.json`, `result.json`, `realism.md` and the two MetaboNet-format
parquets are saved in the output directory. The extraction cache also saves
the exact ordered source:ID selection and verifies settings before reuse.

No output-space equivalence-class count or forecasting utility is established
by this pilot. Even a smoke pass would not authorize a 132.8M-row corpus.
The result reports that limitation explicitly. The next steps depend on the
failure mode: identifiable-axis fitting and posterior predictive validation,
then controller/meal/sensor calibration, then the full untouched distribution
and coverage gates. A failed screen is not repaired by enlarging the file.

The completed 2026-10-27 pilot failed. Its fixed drift-off ablation and capacity
decision are in `docs/synthetic/HOVORKA_POSTERIOR_CAPACITY.md`. The ablation is
reproduced with `python -m synthetic.py_mgipsim.posterior_diagnostics --run
data/output/hovorka_posterior_v1` in the same optional-numba environment.
