# Milestone 9 methods and reproducibility

## Generation and hybrid approach

The synthetic source has two physiological backbones: the open S2008/simglucose
UVA/Padova implementation and an extended-Hovorka integration. Behavioral,
recording, sensor, meal-absorption and clinical-profile settings produce observed
glucose, basal insulin, bolus insulin and carbohydrates on a five-minute grid.
The [yearly delivery report](../synthetic/YEARLY_INTERMEDIATE_DATASETS.md) and
[machine-readable manifest](../synthetic/YEARLY_INTERMEDIATE_DATASETS.json)
define the final production configurations, output checksums and admission rules.
The synthetic replicas reuse finite body/profile families; different exported
IDs are not proof of independent physiological phenotypes.

The forecasting experiments combined two ideas: synthetic pretraining before
real-data fine-tuning, and physiological consistency constraints on intervention
responses. Their original training metadata is preserved under
`docs/evidence/forecasting_experiments/source/docs/metabonet/results/checks/`.
It records architecture, learning rate, split, loss, channel availability,
initialization, context, selected epoch, and streaming settings where available.
The historical loss constrained changes between paired model queries rather than
replacing the observed forecast targets. It included announced-meal and planned-dose
routes; it was not a purely history-only loss. Those implementations and server
launchers were not added to this past-only repository.

## Comparison groups

**One-day group:** R.119 scratch is the matched ordinary-loss real-data control.
R.119 pretrains on the combined Hovorka/Padova yearly source and selects using its
synthetic tail. R.120 uses real MetaboNet validation for pretrain selection. Each
then fine-tunes on the same three real sources: MetaboNet, AI-READI and
evaluation-excluded iLet. These models use 288 history steps, a 24-step forecast,
seed 42, and ordinary MARD forecast loss. R.122 additionally masks the synthetic
file using real-record missingness patterns; its results are retained as a
separate intervention, not folded into the main pretraining comparison.

**Streaming group:** R.124 uses ordinary synthetic pretraining; R.125 adds
physiological consistency loss (weight 0.5) and a planned-bolus channel during
synthetic pretraining. Both fine-tune with physiological loss on real records.
R.80 is the real-data physiological-loss reference. The synthetic streaming runs
use `input_steps=4032`, `min_input_steps=288`, a 120-step (10-hour) horizon,
and carried recurrent memory during training. Minimum accepted input of one day
does not make these one-day models. Their inference context and serving path
must be verified from the original scorer before a new matched comparison.

The original models were also trained with carbohydrate announcements and 50%
announcement dropout. Strict accuracy is the separate withheld-announcement
reading. A future-announcement experiment is never presented as past-only evidence.

## Historical response experiment

The existing probe adds an event to the same input record and subtracts the
unmodified model forecast. The replay selects four routes: carbohydrates logged
at the origin or 30 minutes earlier, and bolus insulin at those same timings.
Meal sizes are 30, 60 and 90 g; insulin sizes are 3, 6 and 9 U. In the original
JSON, insulin cases use the same `30g`/`60g`/`90g` keys as meals, with a conversion
of 10 g per U. Report labels explicitly use the correct insulin units.

The response base and perturbed forecast both retained the original announced
carbohydrate block. Filtering the output to history-event routes does not remove
that conditioning. The replay does not alter inputs or retrospectively turn
these measurements into strict past-only inference.

For a 60 g meal, sign passes if the mean forecast change is positive at 60 and
120 minutes and at least 80% of origins have positive change at 120 minutes.
For a 6 U dose, sign passes if the mean change is negative and at least 80% of
origins have negative change at 120 minutes. Dose passes when the signed mean
120-minute response strictly increases with dose. An additional offset check
asks whether the absolute response to a meal plus its paired bolus is smaller
than the response to the meal alone. This is a heuristic plausibility test,
not proof of causal identification or a calibrated physiological effect size.

These rules were used by the archived verdict script before this report. The
replay independently recomputes them for all included arms rather than choosing
only tests a selected model passes. The four-route selection is a descriptive
reporting view; the original full battery and its negative outcomes remain in
the evidence bundle. It is not a new preregistered success criterion.

## Accuracy and cohorts

Corrected iLet contains 3,173 origins from 88 people. It was repeatedly monitored
during model development and training; it is not a new final holdout. Reported
strict MARD is the equal mean of endpoint MARD at 30, 60, 90 and 120 minutes,
in percent. The selected-checkpoint `full_ilet_best_metrics.csv` is the primary
accuracy source. Its RMSE, when supplied, is also an equal mean of four
endpoint RMSEs, not a pooled all-timestep RMSE. MAE is unavailable in these
aggregate files and is not invented.

The probe JSON also records a withheld MARD. Both sources are preserved because
they differ: for example R.125 pretrain is 22.020 in the monitoring CSV and
22.148 in the probe. Different serving paths and/or numerical execution require
a checkpoint rerun to reconcile; the available aggregates do not establish the
cause. Neither value is silently substituted for the other. Forecast-response
measurements must not be treated as having the same input protocol as strict MARD.

The original report used a 0.03 MARD materiality rule. That is an experiment
decision rule, not a confidence interval or significance test. R.119 fine-tuning
is 0.035 MARD worse than scratch; no accuracy gain is established.

Livia's 219 pump-day origins are a supplementary single-person evaluation.
Insulin-speed handling differs between historical recipes: the general battery
forces ultra-rapid insulin for her, while the R.124/R.125 stage probe does not.
Do not pool or rank those bolus results as if that setting were matched.

For the historical battery, only aggregate response summaries are present. Rounded right-sign shares near
0.8 cannot be resolved beyond the archived rounding. No per-person bootstrap,
paired statistical significance or individual example forecasts can be recovered
from the means. Fresh inference/export is needed for these additions.

## Reproduction levels

1. **Available now:** validate imported file hashes, replay 24 model/cohort
   aggregate records, regenerate tables and response plots, run regression tests.
2. **Completed fresh inference:** five original one-day models evaluated on
   3,013 matched origins from 88 people, with paired person-bootstrap intervals.
   Checkpoints/scalers are received and verified; see
   [ARTIFACT_STATUS.md](ARTIFACTS.md) and the
   [fresh results](../results/training_comparison/COMPARISON.md).
3. **Not required for closure:** new training, extra seeds, larger cohorts,
   new architectures and a new limited-data study.

A new history-only run must supply only the last 288 five-minute history steps,
withhold all post-origin channels, reset recurrent state at every origin, keep
the same eligible origins for every arm, and export person/origin keys and
paired predictions. Streaming checkpoints must be labelled as a changed serving
condition if evaluated with a 288-step memory reset. They must not be silently
merged into the original one-day training comparison.

The prepared runner is `scripts/run_milestone9_checkpoints.py`. The local export
completed on 5 November: 3,013 origins, 88 people, histories shaped `(3013,288,4)`
and separate 24-step target arrays. Origins must already log both event channels
and have positive observed origin glucose. The new protocol withholds all future
inputs, resets state, reports strict MARD and MAE at four endpoints, exports
paired origin-level deltas and uses person-cluster bootstrap intervals for paired
MARD differences. The full five-model GPU run is completed. The R.120 pretrain
passes 4/4 sign checks versus 2/4 for scratch, but has worse MARD (23.001% versus
19.246%). The matched R.119 fine-tune's difference is +0.026 points with paired
95% CI [-0.219, +0.263]. The runtime uses the original kernels, float32 inference,
and an all-NaN decoder block to withhold every future value and availability flag.
Raw keys/predictions remain outside Git; only aggregates and hashes are published.
