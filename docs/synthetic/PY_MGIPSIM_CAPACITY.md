# Initial py-mgipsim capacity screen

## Decision

The next mathematical model selected by the capacity documentation is
**py-mgipsim's extended Hovorka model**, followed by a new joint posterior
virtual population and slow day-to-day state layer. The bundled upstream model
is a useful research base, but this initial screen does **not** support using it
unchanged to generate a large training corpus.

The immediate limit is population support. The upstream release contains 20
fixed virtual patients. Even granting each patient 30 useful days, which this
probe did not establish, that is only 172,800 nominal five-minute rows. The
target corpus contains 132,772,529 rows.

## Probe

`src/synthetic/py_mgipsim/capacity_probe.py` was run against upstream commit
`b985f8c2ea385d1b2b8480957b730866e07772f1`. py-mgipsim is GPL-3.0, so its
source is kept outside this repository and called through an explicit checkout.

The probe:

- loaded all 20 bundled `T1DM.ExtHovorka` patients;
- audited the 35 model parameters;
- integrated the upstream 16-state equations for eight-hour fasting, 60 g meal,
  2 U insulin, and moderate-exercise challenges;
- summarized meal, insulin, and exercise response shapes; and
- applied simple numerical and qualitative response checks.

These are deterministic Stage-0 checks. They are not calibrated against real
people or repeated stochastic calendars.

## Findings

Only 17 of 35 parameters vary across the bundled patients. The standardized
parameter matrix has rank 12, a participation ratio of 5.85, and needs six
components to explain 90% of its variance. Nominal parameter count therefore
substantially overstates supplied population diversity.

The compression is stronger after mapping parameters through controlled glucose
responses. The challenge fingerprints have a participation ratio of 2.54, and
three components explain 90% of their variance. This is evidence of a small
observable response manifold in the supplied 20-person population. It is not a
count of independently qualified virtual people because no repeated-calendar or
measurement-noise floor was available.

All 20 patients integrated to finite glucose values inside the exploratory
20–600 mg/dL bound, remained stable during fasting, and lowered glucose after
the 2 U insulin challenge. Seventeen passed all exploratory response checks:

- Patient 12 had only a 3.8 mg/dL rise after the matched 60 g meal challenge,
  below the 10 mg/dL screen.
- Patients 2 and 11 lowered glucose by 0.0 and 0.87 mg/dL during the moderate
  exercise comparison, below the 5 mg/dL screen.

These failures are flags for scenario and clinical review, not proof that the
patients are invalid. The thresholds are engineering smoke checks, and the meal
challenge used each patient's bundled carbohydrate ratio.

## Capacity and quality verdict

py-mgipsim is promising as an **extensible physiological core** because it is
Python-native, vectorized, exposes internal states, and includes explicit
physical-activity physiology. The bundled population alone cannot provide
enough demonstrated high-quality data:

- 20 fixed patients are far below the required population breadth.
- Observable challenge variation is concentrated in a few directions.
- The release has no fitted joint posterior for generating new qualified people.
- This probe did not test free-living behavior, CGM sensor artifacts,
  real-distribution fit, longitudinal saturation, second-calendar separation,
  or forecasting utility.
- GPL-3.0 obligations must be reviewed before integrating or distributing a
  derivative implementation.

The model should proceed only as a prototype for the documented posterior
population route. It is not ready for cohort-scale generation.

## Next gate

Fit or approximate a joint posterior over a small identifiable set of clinical
and physiological axes, preserve parameter covariance, and add a correlated
daily insulin-sensitivity/action-time process. Generate at least 500 candidate
patients and require:

- at least 80% pass individual numerical and physiological challenge checks;
- at least 100 response profiles separate above a same-patient,
  different-calendar floor;
- event-response and free-living distributions pass a held-out real-data audit;
  and
- a 30-day saturation and second-calendar test supports the credited days.

Only a pass warrants a 60–90-day distribution and longitudinal audit. The raw
result is in `docs/synthetic/PY_MGIPSIM_CAPACITY.json`.

## First free-living capacity result

A bounded follow-up generated **518,400 five-minute rows**: all 20 bundled
patients, two independent 45-day calendars, completed in 100 seconds. The
exploratory policy supplied three jittered meals per day, occasional snacks,
missed and mistimed meal boluses, carbohydrate-count error, and moderate
exercise. A separate correlated sensor-error process was applied to the
interstitial-glucose output. These policy and sensor layers are test fixtures,
not validated py-mgipsim components.

The cohort passed seven of the nine broad realism metrics. It failed:

- time below 70 mg/dL: synthetic median 0.28%, below the real 0.73–6.36% band;
- carbohydrates per day: synthetic median 192 g, above the real 37–185 g band.

The passing medians included mean glucose 152 mg/dL, time in range 70.1%, time
above 250 mg/dL 4.10%, total daily insulin 36.0 U, meal rise 44.1 mg/dL, and
mean absolute five-minute change 5.02 mg/dL. This remains a failed smoke gate;
seven passing marginals cannot compensate for the two failures.

Day-level variability was not distribution matched. Between-person daily-mean
spread was 1.59 times real, within-person daily-mean spread 1.67 times real,
and within-person time-above-250 spread 1.31 times real. Daily-mean lag-1 was
0.394 against 0.280 real, while the 14-day block ratio was 0.369 against 0.413
real. The model-policy combination therefore produced substantial temporal
variation, but too much spread at the person and day levels.

The day-summary saturation ratio fell from 2.50 at 7 days to 1.37 at 14,
0.94 at 21, and 0.73 at 30 days. It was already below the 1.25 sampling-floor
threshold at 21 days; the project convention credits the first tested checkpoint
at or above 30 days, so the generous working cap remains 30 days.

**Correction, 2026-10-27.** The original second-calendar comparison used 45 days
against 45 days while its within-person floor used 10 days against 10 days. This
unequal sample size biases the ratio; the original 0.283 median and 1/20 count
are withdrawn. Rerunning the same 20 bodies and calendar seeds with matched
10-day samples gave a median ratio of **1.024**, with **9/20** at or above 1.25
([corrected raw result](PY_MGIPSIM_FREE_LIVING_MATCHED.json)). These exploratory
ratios have no confidence bounds and do not qualify additional identities.
There were 200 of 19,800 within-person day pairs with glucose RMSE below
5 mg/dL; the closest pair was 0.78 mg/dL.

## Updated train-size prediction

At the generous 30-day cap, matching 132,772,529 rows requires 15,368
independently supported users. The release supplies 20 fixed patients:

- one calendar per patient would produce 172,800 nominal rows, 0.130% of the target;
- hypothetically counting the 9 exploratory second-calendar threshold crossings
  would produce 250,560 nominal rows, 0.189% of the target. Those crossings are
  **not qualified identities**: the confidence-bound and realism gates failed
  or remain unmeasured.

The simulator can mechanically write a `train.parquet`-sized file by repeating
patients and calendars. This experiment predicts that the resulting file would
mostly repeat already-covered response support and would not have demonstrated
realism. **The unchanged model is therefore a no-go for a
132,772,529-row quality corpus.**

The proposed posterior-population extension remains worth testing because the
physiological core ran quickly and generated nontrivial meal, insulin, and
exercise responses. It must supply nearly three orders of magnitude more
qualified body/calendar cells, pass the full real-data audit, and show forecast
utility before corpus-scale generation. The raw free-living result is in
`docs/synthetic/PY_MGIPSIM_FREE_LIVING.json`.
