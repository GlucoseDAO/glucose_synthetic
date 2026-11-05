# Realism-first yearly synthetic datasets for intermediate forecasting experiments

Date: 2026-10-30. The objective is a large, reasonably realistic intermediate
training source. Repeated virtual body types and similar windows are allowed;
the former food-seed separation requirement is not a dataset admission rule.
Forecasting training was explicitly left to the user. The audits below do not
establish an improvement on real-person MARD.

## Delivered files

| Dataset | Retained rows | Users | Complete 365-day users | Broad checks | % of train rows |
|---|---:|---:|---:|---:|---:|
| [Hovorka 1](../../data/output/yearly_intermediate_v1/hovorka/hovorka_year_1.parquet) | 36,053,280 | 478 | 134 | 9/9 | 27.15% |
| [Hovorka 2](../../data/output/yearly_intermediate_v1/hovorka/hovorka_year_2.parquet) | 36,214,560 | 472 | 138 | 9/9 | 27.28% |
| [Padova 1](../../data/output/yearly_intermediate_v1/padova/padova_year_1.parquet) | 12,346,560 | 125 | 99 | 9/9 | 9.30% |
| [Padova 2](../../data/output/yearly_intermediate_v1/padova/padova_year_2.parquet) | 11,882,880 | 123 | 100 | 9/9 | 8.95% |

Combined: **96,497,280 retained rows**, 72.68% of train.parquet by rows; only the four dynamic observed channels are generated.

There are **1,198 exported histories**, including **471 complete 365-day
histories**. The four compressed files occupy 1.66 GB. Hovorka supplies more
volume and a between-user glucose spread closer to the real development
reference. Padova retains a larger fraction of attempted yearly data and has
stronger exploratory day-shape scores, but less daily high-glucose variability
and less between-user spread. Both are reasonable candidates for the requested
intermediate training experiment; neither is established as useful training data
until a comparison on untouched real people is run.

The machine-readable delivery manifest is
[YEARLY_INTERMEDIATE_DATASETS.json](YEARLY_INTERMEDIATE_DATASETS.json), also saved
as `data/output/yearly_intermediate_v1/DATASETS.json`. It contains exact paths,
row/user counts, complete-year IDs, checksums, schemas, retained-duration
percentiles, clinical/template coverage and detailed audit results.

Each A/B pair is **two independent replicas of a one-year cohort**, not years
one and two of a continuous two-year stay. Both use the artificial Jan–Dec 2021
calendar, independent random streams and distinct exported IDs. Body templates
and clinical-profile families are reused. A/B is therefore not a person-disjoint
clinical generalization test.

Every attempted user is simulated continuously for 372 days; one seven-day
burn-in is discarded. There are no monthly physiological resets. The output
retains acceptable contiguous scored periods and preserves the original dates
where periods are rejected. A user with fewer than 365 retained days is a
quality-filtered yearly history with gaps, not a complete 365-day record.
The manifest lists complete-year IDs for experiments that require complete stays.

## Scale and the changed capacity question

The production budget was 512 attempted yearly trajectories per Hovorka file
and 128 per Padova file: 1,280 histories and 134,553,600 scored rows before
filtering, approximately the 132,772,529 rows in `train.parquet`. Additional
calendar replicas are possible; there is no finite mathematical user maximum
once repeated types are allowed. This is a substantial bounded production run,
not a claim that every exported ID is a new biological phenotype.

The earlier V8 stress test asked a different question: how many narrowly spaced
behavior types remain distinguishable above food-seed variation over repeated
calendars. Its small survivor count is not a limit on the number of realistic
segments that can be generated for this relaxed, volume-oriented experiment.
Here, quality filtering happens by period rather than discarding an otherwise
useful year after one bad month. The numerical thresholds themselves are retained.

## Hovorka configuration

The backbone is the existing external py-mgipsim extended-Hovorka integration,
using the frozen V3 joint body/profile calibration. Its 80 fitted compositions
cover 20 body templates and 16 clinical reference contexts. More exported IDs
reuse those compositions with independent food, dose-error and sensor calendars.

Short 30/90-day comparisons tested native slow absorption, 20% fast routing and
40% fast routing. The selected **20% fast / 80% slow** route passed 9/9 pooled
pilot checks and had the smallest pooled standardized discrepancy among the
passing options. It reduces the earlier 40% meal-rise overshoot while addressing
the native model's smoothness gap. The small pilot-score difference is not a
statistically established optimum.

The shared annual driver is
`m(day) = cos(2*pi*(day-15)/365) + 0.2*day/365`, at strength 0.15. It changes
peripheral insulin-action gains, fast/slow gut timing, physical meal budgets,
corresponding planned meal insulin and the quantized meal clock. There is no
direct yearly CGM or controller-target offset, and no increase in sensor noise.
The original discrete feedback/rescue policy remains. These yearly couplings
are conservative assumptions, not estimated annual physiology from the 60-day
reference cache.

Existing sparse-food imputation and imperfect meal-recording assumptions remain,
including the unresolved recording-unit question in one reference context
documented in [the life-process report](hovorka_hybrid/LIFE_PROCESS_RESULTS.md).
No automatic source-data unit correction was applied.

## Padova configuration

“Padova” is the open S2008/simglucose model used in the earlier experiments,
not a licensed later UVA/Padova release. Three short-run configurations tested
the V5 behavior settings, faster gut timing, and fewer missed meal boluses.
The conservative seasonal V5 setting was selected using the same real T1
development-reference summary bands. All three pooled pilots passed 9/9; the
selected configuration had the smallest standardized discrepancy.

A shared calendar climate modulates dinner intake, illness hazard, infusion-site
absorption, outdoor-exercise behavior and dawn timing/gain. Amplitudes are small:
2% dinner/site/missed-bolus modulation, 15% illness-hazard modulation, 10% outdoor
exercise modulation, 10-minute dawn-clock modulation and 3% dawn-gain modulation.
The old direct annual target sine remains off. Existing V5 day-level behavior,
illness, exercise and need processes remain rather than restoring the stronger
yearly configuration that failed earlier.

The installed simulator derivative is compiled directly from its installed
source, without rewriting the physiological equations. Production uses RK4
with 0.25-minute internal steps and the existing minute-level controller,
meal-announcement logic and sensor. Checks compare the installed original
derivative, the original adaptive solver, and half-step refinement: four weekly
cases and two monthly cases agree within 0.01 in the tested CGM/insulin/food
output units. This is numerical validation on those cases, not full clinical
validation of every yearly trajectory. Physical-state and output-limit checks
also run during production.

## Quality admission and gaps

The scored year is checked in contiguous 30-day blocks, plus its final five days.
A block is retained only if:

- Hovorka's hidden-state checks pass, Q1-stage repair fraction is at most 0.1%,
  and sensor clipping is at most 1%; Padova has finite/nonnegative physical mass
  states within numerical tolerance and at most 1% readings at sensor limits.
  Negative relative insulin-action states are not incorrectly treated as negative mass.
- Its mean glucose, CV, time below 70, time above 250 and total daily insulin lie
  inside the observed 64-person real T1 development-reference support.
- Its CGM is finite. No glucose interpolation or generated replacement fills a
  rejected interval.

These are scored-period admission checks; they do not certify discarded burn-in
or removed periods. Cohort medians are additionally compared on all nine broad
realism metrics. Seasonal-bin checks pool retained 30-day summaries inside four
approximately 90-day bins. Day-shape diagnostics use complete windows and the
existing exploratory JEPA encoder, with its previously documented overlapping
training-source provenance and level/scale standardization.

The quality selection is intentionally nonrandom: difficult episodes may be
removed more often. Clinical-context row counts and coverage are reported so
this bias is visible. A passing cohort median does not make every window realistic
or establish full T1 population coverage. The retained trajectories still contain
the assumptions and domain gap of both simulators.

| Dataset | Seasonal-bin checks | Daily-mean SD | Daily TAR SD | Between-user SD | Shape precision / coverage |
|---|---|---:|---:|---:|---:|
| Hovorka 1 | 9/9 / 9/9 / 9/9 / 9/9 | 18.07 | 6.94 | 25.95 | 0.828 / 0.609 |
| Hovorka 2 | 9/9 / 9/9 / 9/9 / 9/9 | 18.03 | 7.02 | 25.75 | 0.750 / 0.750 |
| Padova 1 | 9/9 / 9/9 / 9/9 / 9/9 | 17.95 | 5.37 | 20.09 | 0.906 / 0.766 |
| Padova 2 | 9/9 / 9/9 / 9/9 / 9/9 | 17.85 | 4.43 | 19.47 | 0.969 / 0.797 |

Daily-mean and between-user SD are in mg/dL; daily TAR SD is in percentage points.
The real 30-day development reference has corresponding medians/spread about
21.21, 8.02 and 26.90. Temporal statistics use genuinely adjacent retained days.
Shape comparisons use 32 owners per source and four complete days each, with
the existing real/real distance floor; these proxies are exploratory and not
formal generative precision/recall or forecasting scores.

![Retained dataset volume](YEARLY_CORPUS_SIZE.png)

![Cohort-median realism checks](YEARLY_CORPUS_REALISM.png)

## Training compatibility

Both models export the same core schema: `id`, `date`, `CGM`, `basal`, `bolus`,
`carbs`, `source_file`. CGM is mg/dL, basal is U delivered in the five-minute bin,
bolus is U and carbohydrates are reported grams. The project loader converts
basal to U/hour; do not multiply it before loading. Yearly meta parameters,
actual unlogged food and latent physiological states are not exported as learner
features. No announced future meals or future pump commands are introduced.

Checks through the real training-data adapter verify correct basal conversion
and separate sequences across removed periods. A small adapter fix avoids importing
the legacy annual meal-label parser for datasets that already contain numeric
carbohydrates and have no meal-label column. The large corpora can require a
smaller subject fraction or streaming/chunked loading on memory-limited machines.

For the intermediate forecasting comparison, keep real-person validation
separate from generator calibration/development people, compare the four arms
with equal training-window/optimization budgets first, and assess larger-volume
training separately. Synthetic replica B is not a substitute for a real held-out
validation cohort. Similar templates are allowed here, but file size does not
equal independent information or proven predictive benefit.

## Reproduction and provenance

```powershell
uv run --no-sync --with numba python -m synthetic.yearly_corpus --model hovorka --users 512 --workers 2
uv run --no-sync --with numba python -m synthetic.yearly_corpus --model padova --users 128 --workers 6
```

Frozen selected configurations, per-period decisions, user shards and source
snapshots remain under `data/output/yearly_intermediate_v1/`. Completed shards
allow resuming the production pass. Per-file JSON reports and audit folders
contain the detailed metric bands and window sampling. The final delivery
manifest is generated only after all four files and audits are complete.

**55 focused tests passed**, including the dataset adapter, gap handling, dose/
food units, simulator regressions and Padova solver checks. The core dataset
gap/merge regression also verifies that removed periods cannot become continuous
forecasting sequences. Real input data and previous experimental artifacts are
unchanged. Forecasting-model training and MARD evaluation were not run.
