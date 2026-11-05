# Hovorka V7: four configurations over one continuous year

Date: 2026-10-29. **The year was generated successfully, but a useful one-year
stay is not qualified.** Variability persists throughout the year; the weak
coupled annual trend adds little diversity and does not cure local failures.
The current working pilot span remains roughly **30–60 days**, conditional on
the checks below, rather than 365 proven useful days per configuration.

## Design and staged runs

Four distinct body/clinical configurations were frozen before the new runs.
They had passed the earlier fast-route two-calendar checks and the V3 prospective
check, and were selected at quartile ranks of calibration total daily insulin.
They are four synthetic configurations, not four newly identified real bodies:

| Synthetic ID | Calibration clinical context | Upstream body |
|---|---|---|
| joint_067 | PEDAP:9 | Patient_13 |
| joint_070 | ReplaceBG:241 | Patient_3 |
| joint_000 | ReplaceBG:65 | Patient_2 |
| joint_031 | Loop:388 | Patient_1 |

We retain the existing 40% fast / 60% slow gut route, original sensor process,
discrete treatment policy and calibrated body parameters. The known fast-route
meal-rise issue is not treated as solved. Four configurations cannot validate
population realism; the broad gate is only a small-cohort screen here.

The shared meta parameter is

`m(d) = cos(2*pi*(d-15)/365) + 0.2*d/365`.

Scored day zero is January 1 of the artificial 2021 calendar. All configurations
share the January-15 peak; there are no private seasonal phases. With strength
A, the meta parameter influences:

- Peripheral insulin-action gains: multiply by `exp(-0.10*A*m)`.
- Physical food and planned meal insulin: multiply by `exp(0.06*A*m)`; planned
  insulin is requantized to 0.05 U. Recorded food follows the same intake scale.
- Meal and planned-dose clock: shift together by `15*A*m` minutes, quantized to
  five minutes, preserving delays except for day-edge clamping. The existing
  meal times stay well away from these edges in this experiment.
- Fast and slow gut time constants: multiply by `exp(0.04*A*m)`.

The controller receives current/past CGM and dose/food history. Its target,
sensor noise and hepatic-production coefficient do not receive the trend.
Glucose is never directly shifted. Physiological coefficients evolve during
RK integration; the body, insulin, gut, controller and daily food-budget states
are not reset between months. Burn-in is seven days once per trajectory.

These are explicit experimental couplings, **not estimated yearly physiology**:
the real reference cache contains only 60 days per person. The secular component
does not repeat exactly after a year; no claim beyond this first year is made.
There is no horizon-dependent recentering, so a longer requested run does not
alter its earlier trajectory.

**Sixteen shorter runs preceded the year runs:** 30 and 90 scored days, two
independent seeds, and strengths 0, 0.5 and 1.0; then strength 0.25 at both
durations/seeds after stronger settings failed. No configuration was replaced.

| Trend strength | 30-day numerical survivors, two seeds | 90-day survivors, two seeds |
|---|---:|---:|
| 0, stationary control | 4/4 · 4/4 | 4/4 · 4/4 |
| 1.0 | 4/4 · 3/4 | 4/4 · 3/4 |
| 0.5 | 4/4 · 4/4 | 4/4 · 3/4 |
| 0.25 | 4/4 · 4/4 | 4/4 · 3/4 |

Strength 0.25 still failed its second 90-day calendar: joint_070 had about
1.10% sensor clipping, above the 1% qualification limit. It therefore did
**not** qualify through the declared preflight rule. Following the user's
request to try a year, the weakest tested setting was run as an explicitly
unqualified stress test, with the year seed frozen before the preflights.
This is not a successful amplitude-selection result or a new default.

At strength 0.25, the actual year ranges are approximately ±2–3% in peripheral
gain, ±1–2% in food, ±1% in gut time and ±5 minutes in the quantized clock.
Stronger yearly effects were not retained merely to make months look different.

## Year results and hidden local failures

| Measure | Stationary control | Coupled annual trend |
|---|---:|---:|
| Scored days per configuration | 365 | 365 |
| Scored rows, four configurations | 420,480 | 420,480 |
| Whole-year numerical survivors | 4/4 | 4/4 |
| Whole-year broad checks | 8/9 | 8/9 |
| Within-person daily-mean SD, mg/dL | 18.02 | 18.08 |
| Within-person daily TAR>250 SD, percentage points | 7.00 | 7.09 |
| Daily-mean lag 1 | 0.154 | 0.182 |
| Fortnight-mean SD / daily-mean SD | 0.311 | 0.349 |
| Passing nonoverlapping 30-day blocks | 7/12 | 7/12 |
| Passing prefix under block screen | 30 days | 30 days |
| Longest consecutive passing block stretch | 60 days, days 301–360 | 60 days, days 301–360 |
| All-user passing rolling numerical windows | 282/336 | 274/336 |

The real 60-day reference has within-person daily-mean SD 21.14 and daily TAR
SD 8.46. Annual variation is therefore about 85% and 83–84% of those references;
it has not collapsed to a flat repeating glucose line. However, the whole-year
meal-rise median remains too high: 81.76 and 80.99 mg/dL versus real p90 67.3.
This small cohort exposes a worse meal-rise mismatch than the earlier 80-record
fast-route cohort. Between-configuration daily means have SD about 11.2, so this
four-case subset also does not cover the real population's 25.6 mg/dL spread.

Daily numerical telemetry was added specifically to prevent annual averages
from hiding bad months. Across rolling 30-day windows, the trend arm reaches
**0.213% upstream Q1-stage repairs** versus the 0.1% limit, and **1.319% sensor
clipping** versus the 1% limit. Whole-year fractions dilute these failures and
would wrongly suggest that all periods are clean. Hidden states stay finite
and nonnegative; the failures concern repairs and clipping, not a solver crash.

The operational block screen requires all four numerical checks, at least 8/9
broad medians, daily-mean SD between 70% and 130% of the real reference, and
daily TAR SD at least 60% of real. It is a prespecified **development screen**,
not a certification of useful training rows; allowing 8/9 does not erase the
meal-rise failure. It uses complete nonoverlapping 30-day blocks, so 30/60-day
spans have 30-day resolution. The final five days are included in whole-year and
rolling-numerical checks, but not in the twelve full blocks.

Individual annual variability in the trend arm:

| Configuration | Daily-mean SD, mg/dL | Daily TAR SD, points | Worst fixed 30-day repair fraction | Worst fixed 30-day clipping |
|---|---:|---:|---:|---:|
| joint_067 | 21.63 | 8.80 | 0% | 1.319% |
| joint_070 | 21.95 | 7.54 | 0.104% | 0.741% |
| joint_000 | 13.63 | 6.65 | 0.213% | 0.868% |
| joint_031 | 14.53 | 3.33 | 0% | 0.532% |

![Four yearly trajectories](YEAR_TRAJECTORIES.png)

## Does a different season mean useful new days?

We avoid the Padova mistakes of counting winter–summer separation as capacity
and comparing different sample sizes. The diagnostics compare **14 days versus
14 days**, with a same-user random-split floor, separately inside each 90-day
quarter. Prefix pools contain 14, 30, 45 or 60 days; only 14 are sampled at each
comparison. Both raw daily summaries and residuals after regression on the known
meta parameter are reported. Regression is retrospective analysis only, not
part of the generator or a forecast input.

Median energy-distance ratios to the equal-sample floor:

| Prefix pool | Stationary, raw | Trend, raw | Stationary, trend residual | Trend, trend residual |
|---|---:|---:|---:|---:|
| 14 days | 1.10 | 1.32 | 1.13 | 1.24 |
| 30 days | 1.02 | 1.26 | 0.94 | 1.25 |
| 45 days | 1.00 | 1.28 | 1.15 | 1.31 |
| 60 days | 1.11 | 1.22 | 0.99 | 1.33 |

The stationary arm is near its random floor already at 14–30 days. Trend ratios
are borderline and nonmonotonic, and residualizing does not produce a clear
saturation horizon. These are exploratory point summaries, without confidence
qualification of a useful-day threshold. **They do not prove 60, 90 or 365
independent useful days.** A daily mean that still moves and a curve that lies
above an arbitrary 1.25 point threshold are not sufficient evidence of capacity.

An auxiliary full-day shape comparison samples four owners per source and 32
complete days per owner: 128 windows each. Precision/coverage proxies are
0.734/0.656 for the control and 0.750/0.688 for the trend. With only four real
owners and four synthetic configurations, no confidence bounds, and an encoder
trained on overlapping source families, these small changes cannot establish
an improvement. The sampling differs from earlier 32-owner reports.

![Yearly variability diagnostics](YEAR_VARIABILITY.png)

## What length is supported, and what next?

- **365 days can be computed continuously**, and day-level variation remains
  present throughout. That is the successful technical result of this trial.
- **A clean, realistic, useful 365-day stay is not supported.** The preflight
  did not qualify the trend, local failures remain, and novelty is unresolved.
- **Use roughly 30 days as a conservative development pilot.** Some later
  60-day stretches pass the block screen, but that does not qualify every
  60-day stay or demonstrate forecasting value. This is a working range for
  these four configurations, not a universal model ceiling.

The trend year has 420,480 nominal rows, **0.317% of train.parquet**'s
132,772,529 rows. Including the matched stationary year doubles experiment
output, not useful independent capacity. Four 30-day pilot stays would be
34,560 nominal rows; four 60-day stays 69,120, both still requiring qualification.

Keep this yearly generator and telemetry as a stress harness. Fix absorption/
meal-rise and rare repaired/clipped episodes before enlarging annual trend
strength or adding more seasonal mechanisms. Repeat the short-period test on
independent calendars, then examine a second year only if a first year's local
quality and novelty are established. Do not add a direct CGM offset to manufacture
seasonal variety. No forecasting training was started.

## Artifacts and verification

Canonical yearly files are `data/output/hovorka_hybrid_v7_year/year_trend.parquet`
and `stationary.parquet`. Frozen evidence accompanies this report:
[main results](YEAR_PROBE_RESULTS.json), [short preflights](YEAR_PREFLIGHTS.json),
[per-user, rolling and shape analysis](YEAR_ANALYSIS.json). The output folder also
preserves latent glucose, daily numerical counters, source snapshots and protocol.

```powershell
uv run --no-sync --with numba python -m synthetic.hovorka_hybrid.year_probe
```

Completed output folders are protected from overwrite. **38 focused tests
passed**, including exact equivalence of traced/untraced integrators, daily
counter reconciliation (including partial days), annual forcing equivalence to
explicit upstream parameter changes, unchanged noise, dose quantization, food
mass and prefix consistency. The first 30/90-day year's diagnostics reproduce
their shorter runs. Earlier experiment artifacts and the real data remain unchanged.
