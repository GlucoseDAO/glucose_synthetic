# Milestone 9 - Synthetic and Hybrid Modeling

**Project:** synthetic glucose data and physiological forecasting experiments  
**Evidence cutoff:** 5 November 2026  
**Scope:** completed experiments and reproducible review package

## Summary of findings

The project implemented and evaluated two physiological synthetic glucose data
sources: an open S2008/UVA-Padova implementation through simglucose, and an
extended-Hovorka implementation. The final yearly delivery contains **96,497,280
retained five-minute rows** across **1,198 exported histories**, including **471
complete 365-day histories**. All four delivered pools passed the nine broad
development realism checks. These results demonstrate implemented generation,
quality control and substantial training-data production; they do not establish
clinical equivalence or forecasting benefit.

The main positive downstream finding is **improved physiological plausibility
on selected event-response tests**. A fresh strict past-only GPU evaluation on
3,013 matched origins from 88 people found that the one-day synthetic-pretrained
KronLSTM selected on real validation passed all four history-event sign checks;
the ordinary-loss real-data control passed two. Adding a 6 U bolus at the origin
lowered its 120-minute forecast by 32.5 mg/dL, compared with 21.1 mg/dL for the
control, and met the required consistency across origins. Every future input was
withheld, and recurrent memory reset for each one-day history. The older
conditional-model measurements are retained separately.

**Forecasting accuracy did not improve.** In the fresh run, the synthetic-only
pretrain scored 23.001% MARD against 19.246% for the real-data control. The matched
synthetic-to-real fine-tune scored 19.271%, a difference of +0.026 percentage
points with a paired person-bootstrap 95% interval of [-0.219, +0.263]. Real-data
fine-tuning also weakened several response improvements. Physiological-loss
models trained on real data could improve responses too; synthetic data has not
been shown to be necessary or uniquely capable of producing plausible responses.

The review package preserves successful and negative results, recomputes the
historical verdicts, and includes fresh inference of five verified checkpoints
using the original GPU kernels. No new model was trained. Per-origin predictions
remain outside Git; aggregate results, input/checkpoint hashes and reproduction
instructions are available for review.

## 1. Objective and motivation

Milestone 9 explores integrating synthetic data and/or physiological models into
glucose prediction, particularly when real data are limited. Its deliverables
are an approach description, an implementation or simulation, evaluation against
a baseline, and a findings report. Its success criteria require implementation,
a quantitative comparison, documented performance impact and reproducibility.

Observed treatment records are not clean intervention experiments. Meals may be
omitted or logged late, and insulin can be delivered in response to rising
glucose. A late meal entry recorded alongside a corrective dose can therefore
be associated with a later fall in glucose. A forecasting model may exploit
such associations while responding implausibly when only the meal or dose input
is changed. This is a motivating explanation supported by the project's data
and response audits, rather than an experimentally isolated cause of every
observed model failure.

Synthetic physiology provides controlled meal/insulin dynamics and separates
physical events from their imperfect recording. The experiments tested whether
that structure transfers to learned forecasts, both through pretraining and
through physiological response constraints. Accuracy and response plausibility
were evaluated separately because improvement in one did not imply improvement
in the other.

## 2. Implemented synthetic approach

### 2.1 Physiological backbones and dataset delivery

The Padova branch uses the open S2008/simglucose implementation, not a licensed
later UVA/Padova release. The Hovorka branch integrates extended-Hovorka
physiology with calibrated body/profile combinations. Both support behavioral,
meal, insulin, sensor and recording processes that generate the four dynamic
observed channels: glucose, basal insulin, bolus insulin and carbohydrates.

| Delivered pool | Retained rows | Histories | Complete 365-day histories | Broad checks |
|---|---:|---:|---:|---:|
| Hovorka A | 36,053,280 | 478 | 134 | 9/9 |
| Hovorka B | 36,214,560 | 472 | 138 | 9/9 |
| Padova A | 12,346,560 | 125 | 99 | 9/9 |
| Padova B | 11,882,880 | 123 | 100 | 9/9 |
| **Total** | **96,497,280** | **1,198** | **471** | |

The two files per family are independently seeded replicas of one-year cohorts,
not consecutive years of the same individuals. Body/profile templates are reused.
Each attempted trajectory is simulated continuously for 372 days; seven burn-in
days are discarded. Failed local periods remain calendar gaps rather than being
filled with replacement glucose. The delivery's row count is 72.68% of the real
training file by rows, not a measure of independent clinical information.

Admission combines numerical/state checks, local-period quality filters and
broad comparisons with the real T1 development reference. Passing nine broad
checks is a development diagnostic, not an independent clinical validation.
Earlier capacity and failed-generator probes remain documented and are not
overridden by the later relaxed, repeated-template production objective.

Implementation is in `src/synthetic/`. The complete configuration, audit and
checksum record is in [YEARLY_INTERMEDIATE_DATASETS.md](../synthetic/YEARLY_INTERMEDIATE_DATASETS.md)
and its [JSON manifest](../synthetic/YEARLY_INTERMEDIATE_DATASETS.json).

### 2.2 Forecasting and hybrid experiments

The one-day KronLSTM comparison uses 288 five-minute input steps and a 120-minute
forecast. The R.119 experiment includes synthetic pretraining, real-data
fine-tuning and a matched scratch control. R.120 changes synthetic checkpoint
selection to real validation, then uses the same fine-tuning recipe. R.122 adds
real-like missingness to the synthetic records.

The separate R.124/R.125 comparison uses streaming KronLSTM models with a
10-hour output horizon and history settings up to 4,032 steps. R.124 starts with
ordinary synthetic pretraining; R.125 applies physiological consistency loss
during synthetic pretraining. Both then fine-tune with physiological loss. R.80
provides a real-data physiological-loss reference. These runs are not labelled
as one-day models merely because their minimum accepted history is one day.

The consistency loss penalizes implausible differences between the forecast
with and without an added intervention. Its historical announced-meal and
planned-dose routes are described in the imported methods documents and run
metadata. Their implementation was not added to this past-only repository.

## 3. Evaluation protocol

The main real benchmark is corrected iLet: 3,173 origins from 88 people. It is a
repeatedly used monitoring benchmark with protected time periods from known
people, not an untouched person-disjoint final test. Livia's 219 pump-day origins
provide a separate single-person supplementary check.

Strict forecasting MARD is the equal mean of endpoint MARD at 30, 60, 90 and
120 minutes, expressed as a percentage, with future announcements withheld.
Accuracy below is taken from the selected-checkpoint monitoring CSV.

The historical intervention probe adds meals of 30/60/90 g or boluses of 3/6/9 U
to an origin's input and subtracts the unmodified forecast. This report's main
view contains four event routes: carbohydrates and insulin at the origin and
30 minutes before it. A sign check requires the expected mean direction and at
least 80% of origins with the expected direction at 120 minutes; meal checks
also require a positive mean at 60 minutes. Dose checks require strictly
increasing signed response with dose.

**The original response probes retained announced carbohydrates in both model
queries.** Their selected history-event routes remain conditional response
measurements. They do not establish the result of a new strict past-only
intervention test. Strict MARD is a separate evaluation reading.

The full historical batteries, including failed announcement and other checks,
remain available. The four-route view is descriptive and does not replace the
experiments' original decision rules. No confidence intervals are claimed:
the imported measurements are aggregate summaries, not person-level predictions.

## 4. Quantitative findings

### 4.1 Historical one-day comparison

| Model/stage | Strict MARD (%) | History-route sign checks | History-route dose checks |
|---|---:|---:|---:|
| Real-data scratch control, R.119 | 19.265 | 1/4 | 4/4 |
| Synthetic pretrain, synthetic-tail selection, R.119 | 25.468 | 2/4 | 4/4 |
| Synthetic pretrain then real fine-tune, R.119 | 19.300 | 2/4 | 3/4 |
| Synthetic pretrain, real-validation selection, R.120 | 22.943 | 4/4 | 3/4 |
| R.120 after real-data fine-tuning | 19.635 | 1/4 | 4/4 |

The clearest descriptive response comparison is R.120 pretrain against the
scratch control:

| Input change | Real-data control: mean change at 120 min | Synthetic pretrain: mean change at 120 min | Sign verdict: control -> synthetic |
|---|---:|---:|---|
| 60 g carbs at origin | +20.1 mg/dL | +17.9 mg/dL | fail -> pass |
| 60 g carbs 30 min earlier | +14.0 mg/dL | +35.0 mg/dL | fail -> pass |
| 6 U insulin at origin | -20.3 mg/dL | -30.0 mg/dL | fail -> pass |
| 6 U insulin 30 min earlier | -23.9 mg/dL | -50.1 mg/dL | pass -> pass |

The first row illustrates why mean size is insufficient: the synthetic model
has a smaller mean response but passes the across-origin sign criterion. A
larger response alone is not evidence of greater physiological accuracy.

![One-day historical event-response curves](../results/historical_response_tests/one_day_responses.png)

The matched R.119 fine-tune is 0.035 percentage points worse in strict MARD than
scratch. R.120 fine-tuning is 0.370 points worse than scratch. These experiments
support selected response improvements during pretraining, with an accuracy
tradeoff and incomplete retention through real-data fine-tuning. They do not
support an accuracy benefit from synthetic pretraining.

### 4.2 Physiological-loss streaming comparison

| Model/stage | Strict MARD (%) | History-route sign checks | History-route dose checks |
|---|---:|---:|---:|
| Real-data physiological-loss reference, R.80 | 18.428 | 2/4 | 2/4 |
| Ordinary synthetic pretrain, R.124 | 24.127 | 3/4 | 4/4 |
| R.124 after physiological real-data fine-tuning | 18.480 | 2/4 | 2/4 |
| Physiological synthetic pretrain, R.125 | 22.020 | 3/4 | 4/4 |
| R.125 after physiological real-data fine-tuning | 18.587 | 2/4 | 3/4 |

The physiological synthetic pretrain changes which routes pass, without
increasing the four-route sign count over ordinary synthetic pretraining. In
the broader historical announced-meal test, the R.125 fine-tune produces a
larger mean response (+71.8 mg/dL at 120 minutes) than R.124 (+42.9 mg/dL), but
both pass the original sign criterion. The registered comparison therefore
did not establish an additional sign-check benefit from physiological loss
during synthetic pretraining. The real-data physiological reference also
passes that announced-meal criterion (+44.8 mg/dL).

Neither synthetic fine-tune improves strict accuracy over the real-data
physiological reference. We therefore cannot attribute all physiological
response improvements specifically to synthetic data, or claim that real-data
training cannot learn plausible responses when its objective is changed.

![Streaming historical event-response curves](../results/historical_response_tests/streaming_responses.png)

### 4.3 Missingness and limited-data experiments

R.122 tested synthetic records with real-like glucose/event holes. Its fine-tune
scored 19.322% strict MARD against 19.300% for the ordinary synthetic fine-tune
and 19.265% for scratch. It did not establish an accuracy improvement. Its
selected history-route sign counts are 3/4 before and 2/4 after fine-tuning;
the pretrain's 6 U origin bolus even has a positive mean change (+1.0 mg/dL).
Missingness matching alone did not resolve response fidelity.

The earlier W41 CITRAS experiment explicitly tested limited real data: three
subsets of 27 people. Synthetic-pretrained minus control validation MARD was
-0.034, +0.107 and +0.009, averaging **+0.027**, with one of three pairs favoring
pretraining. The full-data pair was 10.293 versus 10.295, a 0.002 difference
below the original 0.03 rule. Model-derived channels gained a tree baseline
0.025, also below that rule. These are validation results using earlier
synthetic configurations; they are not evidence that the final yearly Hovorka/
Padova delivery improves limited-data performance.

### 4.4 Fresh strict past-only checkpoint evaluation

After receipt of the selected checkpoint bundles, the original KronLSTM GPU
kernels ran locally with Windows Triton 3.6.0.post26, PyTorch 2.10.0+cu128 and
float32 inference on an RTX 3060 Laptop GPU. All twelve transferred checkpoint
hashes matched the archived evaluation records. Five original one-day models
were evaluated; streaming models were not relabelled as one-day models.

The same 3,013 origins from 88 people were used for every model. Eligibility
requires observed origin glucose and prior logging of both event channels,
isolating event-amount changes from introducing an unknown channel. Only the
last 288 history rows enter each model. An all-NaN decoder block satisfies the
announcement-trained architecture's tensor contract while withholding every
future value and its availability flag. No recurrent state carries between
origins. These measurements use a different protocol and cohort subset from
the historical conditional probes and are reported separately.

| Model/stage | MARD (%) | MAE (mg/dL) | MARD difference vs real [95% CI] | Sign / 4 |
|---|---:|---:|---|---:|
| Real-data control, R.119 | 19.246 | 30.20 | Reference | 2 |
| Synthetic pretrain, real-val selection, R.120 | 23.001 | 33.92 | +3.755 [3.192, 4.355] | 4 |
| Synthetic pretrain, tail selection, R.119 | 25.463 | 36.65 | +6.217 [5.349, 7.145] | 2 |
| R.119 synthetic-to-real fine-tune | 19.271 | 30.75 | +0.026 [-0.219, 0.263] | 3 |
| R.120 synthetic-to-real fine-tune | 19.614 | 31.16 | +0.368 [0.127, 0.615] | 1 |

MARD and MAE equally average the four endpoint errors. Confidence intervals
resample entire people while preserving paired origins, with 2,000 draws and
seed 42. They are conditional on the selected checkpoints and do not capture
training-seed uncertainty. Route-level response intervals are descriptive and
are not adjusted for multiple comparisons.

| Input change | Real-data mean change | R.120 pretrain mean change | Sign verdict: real -> synthetic |
|---|---:|---:|---|
| 60 g carbs at origin | +21.8 mg/dL | +18.2 mg/dL | fail -> pass |
| 60 g carbs 30 min earlier | +15.7 mg/dL | +33.6 mg/dL | pass -> pass |
| 6 U insulin at origin | -21.1 mg/dL | -32.5 mg/dL | fail -> pass |
| 6 U insulin 30 min earlier | -23.5 mg/dL | -53.5 mg/dL | pass -> pass |

The fresh run confirms selected response improvements without requiring future
carbohydrate information. It also shows that this benefit is configuration
dependent: synthetic-tail selection passes only two sign checks, and fine-tuning
the real-validation-selected pretrain reduces four passes to one. The matched
R.119 fine-tune's accuracy difference includes zero and is below the historical
0.03 point rule. No forecasting accuracy benefit is established.

For the origin bolus, the share of forecasts with the expected negative response
at 120 minutes rises from 75.3% to 89.6%, a paired increase of 14.3 percentage
points (descriptive person-bootstrap 95% interval: 11.9 to 16.9 points). This
measures response consistency rather than calibrated treatment-effect accuracy.

The full curves still show defects, including early positive responses to added
insulin in several models. Passing the endpoint sign checks does not establish
physiological correctness throughout the forecast or clinical validity.

![Fresh strict past-only response curves](../results/training_comparison/responses.png)

The [fresh comparison](../results/training_comparison/COMPARISON.md) and [structured results](../results/training_comparison/comparison.json)
include all route results, paired uncertainty and input/checkpoint provenance.

## 5. Interpretation and limitations

The supported achievement is a working synthetic-data platform plus evidence
that physiological training structure can improve selected learned
carbohydrate/insulin responses. This addresses a dimension of model behavior
that aggregate forecasting error alone misses. The platform supports controlled
experiments where recorded real-world events are sparse or ambiguous.

The evidence does not establish superior clinical forecasting, causal treatment
effects, safe dosing behavior, an accuracy gain, or an improvement for every
route. Real-data physiological loss is a competing explanation/control for
some improvements. Backbone-specific attribution is also unresolved: the
pretraining corpus combined Hovorka and Padova, so the downstream outcomes do
not independently establish the contribution of each generator.

Several reproduction limits remain explicit. The selected weights and fitted
scalers have now been received and hash-verified. Historical accuracy sources differ for
some streaming runs: for R.125 pretrain, monitoring MARD is 22.020 while the
probe's withheld MARD is 22.148. A fresh checkpoint run is needed to resolve
the serving/execution difference for streaming models. The new one-day experiment
does provide paired person-bootstrap intervals and saved origin-level predictions;
those cannot be retroactively inferred for the historical aggregates. Livia's
historical insulin-speed settings differ across recipes and her results must
not be pooled as a matched population comparison.

A fresh strict past-only response comparison is now completed for five original
one-day models. No
matched one-day synthetic-plus-physiological-loss checkpoint was identified;
the streaming model must not be relabelled to fill that gap.

The fresh results remain a known-person monitoring evaluation on a selected
subset, not an untouched clinical test. They do not isolate the impact of each
simulator family or show that synthetic data is the only way to obtain plausible
responses. Its targets and provenance are stored separately from model inputs.

## 6. Reproducibility and deliverable status

The evidence bundle contains 169 files (1,848,862 bytes), with a SHA-256 import
manifest and explicit source worktree provenance. The standalone CPU replay
verifies those files, recomputes selected verdicts from the raw response JSON,
cross-checks every verdict against the archive, and writes 24 model/cohort
records plus CSV/JSON tables and figures. The five-model fresh run additionally
verifies matched origin/target alignment, preserves per-origin predictions
outside Git and publishes only aggregate measurements and provenance.

```powershell
uv run python -m synthetic.milestone9
uv run python -m pytest tests/test_milestone9.py -q
uv run python scripts/report_milestone9_fresh.py
```

The focused implementation/evidence suite passed **42 tests with 1 skip** on
5 November 2026. The skipped existing physiological-channel test requires an
optional external dependency. Validation details and command are in
[VALIDATION.md](../physiology_review/VALIDATION.md).

| Milestone 9 requirement | Delivered evidence | Remaining qualification |
|---|---|---|
| Synthetic/hybrid approach described | This report and methods documentation | Historical conditional and strict protocols are distinguished |
| Implementation or simulation available | Generator code, production configurations, dataset audits | Binary datasets/checkpoints are not in Git |
| Quantitative baseline comparison | Fresh five-model past-only run, historical streaming comparisons, full batteries | Streaming remains a separate historical protocol |
| Performance impact documented | Selected response improvements and negative accuracy results reported together | No universal or causal advantage claimed |
| Methodology reproducible | Fresh paired outputs/provenance, hash-verified replay, run metadata and tests | Binary/private inputs remain outside Git |

The implemented methods, simulation deliverables and quantitative comparisons
are available for review. [Artifact status](../physiology_review/ARTIFACTS.md)
records the verified transfer and working runtime. No additional server files
are required for the completed main comparison.

## Evidence sources

- [Current review guide](../physiology_review/README.md) and [evaluation method](../physiology_review/METHODS.md).
- [Generated comparison](../results/historical_response_tests/COMPARISON.md), [CSV measurements](../results/historical_response_tests/comparison.csv), [structured results](../results/historical_response_tests/comparison.json).
- [Fresh strict comparison](../results/training_comparison/COMPARISON.md) and [paired aggregate results](../results/training_comparison/comparison.json).
- [Frozen import manifest](../evidence/forecasting_experiments/IMPORT_MANIFEST.json) and [migration record](PROVENANCE.md).
- [Yearly dataset delivery](../synthetic/YEARLY_INTERMEDIATE_DATASETS.md) and [manifest](../synthetic/YEARLY_INTERMEDIATE_DATASETS.json).
- [Earlier full-data W41 result](../synthetic/SMOKE_v1.md) and [limited-data result](../synthetic/SMOKE_low.md).
- [Archived synthetic/physiological experiment interpretation](../evidence/forecasting_experiments/source/docs/metabonet/models/SYNTHETIC_PHYSIOLOGICAL_PRETRAIN.md); its local worktree status is recorded in the import manifest.
