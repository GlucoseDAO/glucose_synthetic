# Extended Hovorka V4: food, logging and intraday dynamics

Date: 2026-10-29. **Implemented and tested; do not promote over V3.** This
bounded experiment improves one exploratory shape measure, but loses clinical
coverage, population spread and numerical survival. It does not increase the
supported volume of useful data. V3 remains the working baseline.

## Construction

The new `life.py` keeps the external extended-Hovorka equations, equilibrium
constraint, discrete treatment policy and sensor process. It adds explicit
mathematical processes for:

- Meal counts, clock-time intensity and meal-size dispersion, estimated from the
  first 14 days of the same 16 calibration people. Sparse diaries shrink toward
  better-logged calibration donors. Zero diary days are treated as potentially
  incomplete records, not evidence of fasting.
- Competing latent food budgets for sparse diaries: the previous median
  imputation, a small log-linear food-versus-total-insulin prior, and its upper
  residual-scale alternative. The prior uses nine better-logged donors; it is
  an uncertain intake assumption, not an identified physiological relationship.
- Separate physical intake, perceived carbohydrate counts, recorded counts and
  meal-dose decisions. Perception has 0.15 log SD. The same perceived count feeds
  meal dosing and the controller's carbohydrate estimate.
- Either native slow absorption or 40% fast / 60% slow meal input, using the
  upstream model's existing gut inputs. Rescue carbohydrates retain their fast
  route. No extra physiological state or artificial sensor variance was added.

Food mass is conserved across the 15-minute meal input. Delayed doses outside
the simulation horizon are omitted rather than moved backward. Tests check
prefix consistency, calibration-only fitting, unit separation and equivalence
of mixed routing to an explicit split of upstream inputs.

## Protocol and results

The initial screen reused all 96 V3 body/profile proposals and their fitted
insulin/gut timings, while fitting peripheral sensitivity, intake hypothesis
and absorption mix. Both independent calibration calendars had 14 scored days
after seven burn-in days. Numerical feasibility was mandatory on both.
Only 77 proposals were feasible; equal clinical-profile quotas left 16 records.

A bounded refinement kept those 77 feasible selections **exactly unchanged**
and searched insulin-time scales 0.4, 0.6 and 1.0 only for the 19 calibration
failures. Gut timing stayed fixed. This recovered eight proposals: 85/96 were
feasible, permitting a balanced cohort of 48 (three per clinical profile).
The reused 64-person development audit never entered parameter fitting.
Its results informed the decision to run the refinement, so neither audit is
an untouched final holdout.

| Measure | V3 baseline | V4 initial | V4 refined | Real T1 reference |
|---|---:|---:|---:|---:|
| Balanced configurations | 80 | 16 | 48 | 64 people |
| Scored days per independent calendar | 60 | 60 | 60 | 60 |
| Broad realism checks, calendars 1 / 2 | 8/9 / 8/9 | 8/9 / 8/9 | **7/9 / 7/9** | — |
| Numerical/clipping survivors, calendars 1 / 2 | 67 / 66 | 11 / 10 | 36 / 35 | — |
| Survivors common to both calendars | 61 | 10 | **33** | — |
| Within-person daily-mean SD, mg/dL | 18.31 / 18.52 | 19.16 / 16.78 | 19.16 / 17.99 | 21.14 |
| Between-person daily-mean SD, mg/dL | 26.29 / 26.48 | 19.58 / 18.63 | **20.83 / 20.00** | 25.55 |
| Within-person daily TAR>250 SD, points | 7.05 / 6.84 | See frozen JSON | 5.86 / 6.15 | 8.46 |
| Daily-summary classifier AUC | 0.716 / 0.702 | 0.729 / 0.718 | 0.729 / 0.731 | Ideally near 0.5 |
| Classifier grouped by originating clinical profile | 0.701 | Not run | **0.752** | Ideally near 0.5 |
| Shape precision proxy | 0.656 | Not run | **0.734** | Exploratory |
| Shape coverage proxy | 0.641 | Not run | **0.609** | Exploratory |

Each refined calendar contains 829,440 rows; total audit output is 1,658,880
rows. Both refined calendars fail five-minute movement and time below 70 mg/dL.
Population spread reaches only 78–82% of real, while within-person variation
reaches 85–91%. No near-duplicate daily pairs fall below 5 mg/dL RMSE in the
first calendar, but nonduplication alone does not establish realistic variety.

Of the 33 common numerical survivors, only 14/16 originating clinical profiles
remain: ReplaceBG:65 and ReplaceBG:60 lose every configuration. ReplaceBG:288,
which V3 lost during its third calendar, retains three here. Fixing that one
context has therefore not solved population coverage. V4 has not undergone
V3's separate stress test or third prospective calendar; its 33 survivors are
at an earlier qualification stage than V3's final 56.

Shape diagnostics use the same 32 owners/configurations per source and four
complete days per owner: 128 windows each. Two-sided comparisons use 64 windows
per source per split and a real-person-disjoint real/real distance floor.
The existing JEPA encoder removes level/scale and saw overlapping source
families during training. The proxies have no uncertainty bounds and are not
formal precision/recall or a useful-row discount. Their mixed movement and
the visibly shifted PCA cloud do not establish an improvement. Changing input
processes, fitting objective and selected cohort together also prevents causal
attribution of gains to a particular component.

## Recording-unit ambiguity discovered

ReplaceBG:288 has 50 positive carbohydrate entries in its first 14 days, with
values 1–6.5, median 5 and a raw daily total of 15.93. Glucose at these entries
ranges from 87 to 381 mg/dL; none is below 80. Recorded bolus averages 58.61 U/day.
Across its entire cached 60-day record, 212 positive entries have median 5 and
maximum 7. It is the only cached person with at least 120 entries and maximum
below 15.

This might reflect exchanges instead of grams. Manufacturer documentation
shows that both recording units exist and that an exchange can represent about
15 g ([pump manual](https://www.medtronicdiabetes.com/sites/default/files/library/download-library/user-guides/x15_user_guide.pdf)).
It does **not** identify this person's device or establish their units.
Selective recording of small foods with larger meals omitted is also plausible.

The experiment therefore included an explicit alternative with physical intake
238.93 g/day and recorded values divided by 15. The real file was never changed.
**No selected refined configuration chose the exchange hypothesis.** This is
not evidence that the units are grams: the simulator and policy can compensate
for observation errors. A confirmed source dictionary would be needed before
correcting units. Current canonical synthetic `carbs` stores reported values;
an unverified scale-15 configuration would not be suitable for training as grams.

## Capacity and development decision

33 × 60 × 288 gives **570,240 nominal rows per calendar**, or **0.43%** of
`train.parquet`'s 132,772,529 rows. This is a numerical survivor budget, not
demonstrated useful data. Its two calendars are not a continuous 120-day stay.
V3's 56 prospectively surviving configurations give 967,680 nominal rows
(0.73%), also without demonstrated forecasting benefit. Four generated dynamic
channels do not reproduce the full training schema. No training arm was started.

Keep V3 as the baseline and retain the V4 components for controlled ablations.
The next bounded experiment should change only the meal-count/timing layer on
a fixed V3 pairing set, preserving food budgets, perception, absorption and
selection rules. Then test perception and mixed absorption separately, refitting
response axes when changing the physical input process. This will distinguish
useful mechanisms from selection effects before combining them again. Freeze a
new, unused person split before any final promotion claim. Further enlargement
of the current V4 grid is not justified by this result.

## Evidence and reproduction

Frozen results: [initial V4](LIFE_INITIAL_RESULTS.json),
[refined V4](LIFE_REFINED_RESULTS.json), and
[shape/coverage/provenance checks](LIFE_DIAGNOSTICS.json).
The PCA is [V4_WINDOW_PCA.png](V4_WINDOW_PCA.png).
Run artifacts remain under `data/output/hovorka_hybrid_v4/` and
`data/output/hovorka_hybrid_v4_refined/`; the initial source snapshot is in
the first run's `source_snapshot/`.

```powershell
uv run --no-sync --with numba python -m synthetic.hovorka_hybrid.screen_life
uv run --no-sync --with numba python -m synthetic.hovorka_hybrid.screen_life --refine-from data/output/hovorka_hybrid_v4 --output data/output/hovorka_hybrid_v4_refined
```

Completed run directories are protected from overwrite. The refined run took
165 seconds, retaining prior feasible fits; that excludes the initial search,
diagnostics and compilation and is not an engineering-speed estimate.

Validation: 29 focused tests passed across the new life-process tests and the
existing population, calibrated controller, hybrid, posterior, capacity and
auxiliary-reference suites. Artifact checks additionally verified that all 77
previously feasible fits were retained exactly and that numerical survivor
masks reproduce the saved count of 33.
