# Plan: synthetic data for past-only glucose forecasting

> **Milestone closure, 5 November 2026:** further research is frozen for the
> grant review. The [Milestone 9 review guide](../physiology_review/README.md) is the
> current entry point. The [report](../research/SYNTHETIC_MODELING.md) includes
> later KronLSTM results, their negative accuracy outcome and selected historical
> physiological response improvements. The remaining text preserves the earlier
> experiment plan and status history; it is not a queue for new training.

## Intermediate dataset delivery (2026-10-30)

The current request prioritizes realism and training volume and permits similar
users. Four yearly-cohort files are delivered: two Hovorka and two S2008/Padova,
with **96,497,280 retained five-minute rows** (72.68% of train.parquet),
1,198 exported histories and 471 complete 365-day histories. Yearly drivers
influence physiology/behavior; failing local periods remain calendar gaps.
All four pools and all four seasonal bins per pool pass the nine broad checks.
These are development realism diagnostics, not demonstrated forecasting utility.

This production experiment reuses finite body templates with independent
calendars; it does not overturn the earlier strict-separation capacity results.
The former prohibition on a large S2008 corpus below describes that stricter
objective, not the present seed-replica experiment. The next evaluation is on
untouched real people. Per the user, deliver datasets and audits without training.
See [delivery report](YEARLY_INTERMEDIATE_DATASETS.md) and
[four-file manifest](YEARLY_INTERMEDIATE_DATASETS.json) for exact paths, checksums,
complete-year IDs, quality filtering and remaining domain gaps.

## Historical status freeze (2026-10-26)

This records the earlier strict-capacity contract. Its past-only forecasting
constraints still apply; the delivery above changes the data-volume objective.
Older W41 and Phase 1 text is evidence, not the current queue.

- v3 and v4 passed the nine-metric median-in-band smoke gate. The meal-rise failure
  at 64.6 mg/dL was v2.
- v5 supports a working useful-stay cap of about 30 days. Its long probe used eight
  people; the second-calendar separation test was not run.
- v6 is a failed year-long probe, not a cohort configuration: it failed time in
  range and meal rise, and within-winter capacity was at the floor by 14 days.
- The supported S2008 ceiling is about 120–180 body-policy cells times 30 days, or
  1.04–1.56 million rows. Do not plan a 132.8-million-row S2008 corpus.
- The bundled py-mgipsim Hovorka population failed its first free-living screen:
  two of nine smoke metrics missed and the exploratory day-distance curve fell
  below its floor around 21–30 days. A corrected matched-size reanalysis found
  9/20 second calendars above the point threshold, without the required confidence
  bounds. Twenty bodies × 30 days gives 0.173 million nominal rows; no qualified
  calendar count or quality-adjusted ceiling is established.
- The experimental Hovorka-Deichmann generator also remains unqualified. Its
  defaults failed six of nine smoke metrics; post-hoc tuning reached eight of
  nine but did not solve population validation or capacity. Further work starts
  with a real-data-fitted joint posterior, not another scalar tuning pass.
- The capacity report in `docs/research/model_capacity/REPORT.md` governs
  model-family selection and Stages 0–7. This file governs forecasting arms,
  past-only constraints, controls, and the 0.03 MARD materiality bar.

The goal is a lower MARD on real people. A mathematical model of glucose can contribute in two ways:
pretraining on simulated people, and a model-derived input to a learner trained on real people.
Both were measured once, in the W41 smoke test, and neither cleared the bar that test set in advance.
This plan is the next round. It keeps those results and changes the part of each setup that made
the null hard to read.

The score is validation MARD on people who are not in the training file. A difference under 0.03 MARD
is not a result. Forecasts stay past-only: 24 hours of glucose, basal, bolus and carbohydrates, no
announced meals, no future pump commands.

## What already stands

The current UVA-versus-Hovorka comparison, conditional volume budgets relative
to `train.parquet`, development checkpoints and backbone recommendation are in
[UVA_HOVORKA_COMPARISON.md](UVA_HOVORKA_COMPARISON.md). These are planning
estimates, not validated useful-row counts or a change to the quality gates.

### Extended-Hovorka 30-day user-capacity stress test (2026-10-29)

V8 measures same-body food-calendar variation, then tests local response changes
and coherent insulin-requirement/intake changes. The coupled search reaches
4,096 nested proposals: 980 pass individual checks on both selection calendars,
but only 17 form a separated population-summary-constrained set under the
1.25 × food-null-p90 rule. Fresh calendars reduce 17 → 6 → 3 without refill.
The final pool loses hard-T1 contexts and passes only 7/9 broad checks, so no
general useful-user capacity is qualified. Do not count parameter vectors or
seed changes as independent useful users. Retain coherent clinical scaling,
but fit stable joint regions and preserve clinical coverage before expanding.
[Report](hovorka_hybrid/USER_CAPACITY_RESULTS.md).

### Extended-Hovorka four-configuration year trial (2026-10-29)

V7 adds a shared yearly meta parameter coupled to peripheral action, food,
meal clock and gut timing, with original sensor/target assumptions. Sixteen
30/90-day tests precede continuous stationary/trend 365-day runs for four fixed
configurations. No nonzero amplitude passes both preflight calendars; the weakest
is therefore an unqualified annual stress test. Daily variation persists, but
local repairs/clipping are hidden by passing year-wide numerical averages.
Both arms pass 7/12 operational 30-day blocks, with a 30-day passing prefix and
a longest later 60-day block stretch. No useful-year or capacity increase is
established. Keep the telemetry/stress harness; fix meal rise and local failures
before strengthening annual effects.
[Report](hovorka_hybrid/YEAR_PROBE_RESULTS.md).

### Extended-Hovorka sensor/absorption separation (2026-10-29)

V6 shows that calibration-only sensor decomposition is not uniquely identified.
Its sensor sensitivity arm fixes the broad movement check but loses hypoglycemia
and day-shape coverage. Retain V3's sensor settings. An isolated 40% fast / 60%
slow gut-input arm improves clean multi-lag movement and reaches 9/9 then 8/9
broad checks; meal rise overshoots on calendar 2. It has 58 common numerical
survivors across all 16 clinical contexts, without a new stress/third-calendar
qualification or proven useful-row expansion. Keep V3 as baseline; next jointly
calibrate absorption split and gut timing with food/sensor/policy frozen.
[Full evidence](hovorka_hybrid/OBSERVATION_AND_GUT_RESULTS.md).

### Extended-Hovorka controlled meal ablations (2026-10-29)

V5 replays V3 exactly, then isolates timing and meal structure on the fixed
80-record pool. Timing improves some daily-variation measures but loses numerical
survival and real-window coverage. A calibration-only response refit selects 64
balanced records; 45 pass both 60-day numerical checks and stress, across all 16
clinical profiles. On the same 64 pairings, V3 retains 48. Broad checks remain
8/9 and 7/9; do not promote or expand V5. V3 stays the baseline. Next investigate
sensor versus physiological short-lag structure, rather than further meal-grid
expansion or arbitrary noise inflation. Full evidence:
[hovorka_hybrid/MEAL_ABLATION_RESULTS.md](hovorka_hybrid/MEAL_ABLATION_RESULTS.md).

### Extended-Hovorka food/life-process experiment (2026-10-29)

V4 tests empirical meal counts/timing, latent food budgets, separate perceived
and recorded carbohydrates, and native fast/slow gut routing. Its bounded
calibration refinement produces 48 balanced configurations, but only 33 pass
both 60-day numerical checks and two clinical profiles lose all survivors.
The broad gate regresses to 7/9; shape precision improves while coverage falls.
Do not promote or enlarge V4. V3 remains the working baseline; retain these
components for individual ablations on fixed pairings. No forecasting benefit
or larger useful-row capacity is established. Evidence and the newly discovered
recording-unit ambiguity are in
[hovorka_hybrid/LIFE_PROCESS_RESULTS.md](hovorka_hybrid/LIFE_PROCESS_RESULTS.md).

### Extended-Hovorka joint population (2026-10-29)

V3 fits each template/profile pairing on two calibration calendars instead of
transferring multipliers. Of 96 proposed pairings, 93 admit a feasible fit; an
equal-profile quota selects 80 for two 60-day audits. Population spread now
matches the reference closely and daily-mean variation reaches 87–88% of real.
The broad gate remains 8/9. Sixty-one configurations pass both numerical checks;
56 survive a fresh third calendar, but one clinical context loses all survivors.
JEPA shape diagnostics also expose incomplete real-window coverage. This is a
larger computationally passing candidate pool, not demonstrated useful training
capacity. Keep pretraining/scaling stopped; the next focus is uncertain food/
logging and within-day dynamics. Full evidence is in
[hovorka_hybrid/JOINT_POPULATION_RESULTS.md](hovorka_hybrid/JOINT_POPULATION_RESULTS.md).

### Extended-Hovorka response calibration (2026-10-28)

V2 replaces template-derived meal dosing and near-continuous feedback pulses
with empirical treatment budgets, discrete corrections and three constrained
response axes. A 12-point grid is fitted on the first 14 days of 16 calibration
people before audit. Both 45-day calendars pass 8/9 broad realism checks;
daily-summary classifier AUC is 0.670/0.688 and daily-mean spread reaches
78–80% of real without physiological drift or more sensor noise. It remains
unqualified: only 25/32 records pass numerical/clipping rules in both calendars,
population spread is excessive, and a same-input diagnostic exposes poor
transfer of fitted multipliers between body templates. Keep pretraining and
scaling stopped. Results and the next joint-configuration fitting step are in
[hovorka_hybrid/CALIBRATED_RESULTS.md](hovorka_hybrid/CALIBRATED_RESULTS.md).

### Extended-Hovorka composition: first screen (2026-10-27)

The user selected extended Hovorka as the primary backbone for a separate
composition experiment. The new `src/synthetic/hovorka_hybrid/` implementation
anchors bodies to basal equilibrium, separates actual/logged food, and compares
fixed versus causal-feedback basal without physiological drift. Thirty-two
records, two 45-day calendars and both policy arms produced 1,658,880 attempted
rows. Fixed basal passed 5/9 and 6/9 realism checks; feedback passed 4/9 in both
calendars. Feedback qualified 31/32 and 30/32 numerically but reduced daily-mean
variation to 35–39% of real. Neither arm is qualified for scaling or pretraining.
The first-results report, limits and next decision are in
[hovorka_hybrid/FIRST_RESULTS.md](hovorka_hybrid/FIRST_RESULTS.md).

### Joint-posterior pilot update (2026-10-27)

The next primary-route approximation was implemented and screened: four joint
Hovorka axes, 512 calibration particles across 16 real people, 500 posterior
challenge draws, and 80 synthetic people with two 60-day calendars, audited
against 64 different real people. It remains unqualified. Only 10 calibration
people had valid particles (median importance ESS 1/32). The short challenge
accepted 88%, but long-run numerical acceptance fell to 5/80 and 4/80; realism
passed only 2/9 metrics. A fixed drift-off diagnostic improved numerical
acceptance to 63/80 and realism to 4/9, but population spread and the classifier
screen still failed. Do not scale or pretrain on this output. The results and
next inference requirements are in
[HOVORKA_POSTERIOR_CAPACITY.md](HOVORKA_POSTERIOR_CAPACITY.md).

### Mechanistic shortlist screens (2026-10-27)

The follow-up direction is to screen different mathematical model families
quickly, reserving informative components for a later explainable model.
ReplayBG's bounded finite-fit pilot passed 5/9 realism checks but had only 23%
of real within-person daily-mean variation; it is not a qualified scaling
configuration. Roy–Parker exercise/FFA, E-DES meal absorption and the Wang delay
core received controlled equation-level probes, not full population audits.
Sorensen and AIDA need executable T1D integrations before comparable cohort
tests. Decisions, component notes, limits and the frozen results are in
[MECHANISTIC_MODEL_SCREENS.md](MECHANISTIC_MODEL_SCREENS.md).

The cross-model interpretation and proposed explainable hybrid are in
[MODEL_COMPLEXITY_AND_HYBRID_DESIGN.md](MODEL_COMPLEXITY_AND_HYBRID_DESIGN.md).
It distinguishes measured results from design hypotheses and qualifies the
interpretation of distributional saturation as a useful-sample ceiling; it
does not change this plan's active experiment gates.

An additional short-record, multi-group glucose reference is profiled in
[AI_READI_REFERENCE.md](AI_READI_REFERENCE.md), with train-only machine-readable
bands in [AI_READI_REFERENCE.json](AI_READI_REFERENCE.json). The CSV has no
explicit T1 diagnosis label; its insulin-dependent group is not a substitute
for the confirmed-T1 reference. It supplies no meal or insulin-dose columns.
Use its groups separately for auxiliary glucose realism and controlled
pretraining experiments; keep T1-held-out utility as the primary target.

The W41 write-up is [README.md](README.md) in this folder. Short form:

| Question that was actually run | Result | What it does not answer |
|---|---|---|
| Population insulin-on-board and carb-on-board channels, added as features to a tree | 19.08 vs 19.11 mean MARD. Gain 0.025, under the bar | A model that issues the forecast itself, with the learner fitting only the correction. The smoke gave the channels to a tree that still predicted the full change |
| CITRAS fine-tuned on the full corpus from a synthetic pretrain | 10.293 vs 10.295 validation MARD. Tie | A model trained from scratch. CITRAS already carries a large real-data pretrain, and the fine-tune then sees about 12 million real windows |
| The same start, fine-tuned on three draws of 27 real people | Mean change +0.027 MARD, one draw of three better | The same, for the same reason. The public CITRAS weights already know the task, so 27 people barely move the 60-minute number (17.3 to 18.1, against 17.30 at full data) |
| Realism of the second simglucose cohort, 500 people | Eight of nine gate metrics inside the real band. Meal rise failed: synthetic median 64.6, real band 28 to 63 | A cohort that passes the gate. Pretraining ran anyway, on a shallow checkpoint (epoch 1 of 4) |

Those four rows are closed. They are not rerun with a new seed, a longer schedule, or a retuned generator.

## The two mechanisms

**Pretraining.** Simulated days are extra trajectories. They can help only when the real sample is too
small for the network to learn the dynamics itself, or when the real record is thin in a region the
simulator can thicken (hypoglycemia, a missed bolus, the hour after a large meal). They cannot help
by being a warmer start for a foundation model that is about to be fine-tuned on millions of real
windows. The competition saw the same pattern: pretraining was worth about 0.24 MARD against small
scratch models and nothing against TFT or ConvTransformer once those models had two or three days of
real history (`docs/COMPETITION_LESSONS.md`).

**Model as an input.** The learner already receives basal, bolus and carbohydrates. A channel that is
a fixed filter of those three series is a feature the tree can rebuild, which is what the 0.025 gain
looks like. A mathematical model earns an input channel when it contributes one of these:

- the forecast, so the learner predicts the correction to the model rather than the glucose;
- a person-specific parameter (insulin sensitivity, carb ratio, basal need) estimated from days
  before the forecast origin;
- a latent state (plasma insulin, gut glucose) from a compartment model fit on that same past.

Anything else repeats the smoke.

## Which simulator does which job

[simglucose](https://github.com/jxx123/simglucose) is the UVA/Padova 2008 type 1 model, 30 published
virtual patients (10 adult, 10 adolescent, 10 child), a CGM noise model and a pump. It is a body.
The backend in `src/synthetic/generators/uva_padova.py` wraps it: the published patient
is jittered only in parameters that vanish at the fasting steady state, and a behaviour model
supplies meals, missed boluses and a hand-rolled automated-delivery loop. Use it to generate
multi-day series for pretraining. It does not contain a modern automated-insulin algorithm, exercise,
illness, or a circadian change in insulin need. The open release is the 2008 model; the later FDA
simulator (more patients, dawn phenomenon) is not in that repository.

[Tidepool's data-science simulator](https://github.com/tidepool-org/data-science-simulator) is a
patient-plus-controller rig built for Loop risk analysis. Its metabolism is the Palerm insulin curve
and the Cescon carbohydrate curve, which this tree already reimplements as 5-minute kernels in
`src/synthetic/physio_channels.py` and checks against Tidepool's formulas. Use those curves as the
mathematical model in the input arms. Use the simulator's Loop controller as a behaviour policy when
a synthetic cohort needs microboluses: the real bolus-per-day 90th percentile is 62 and the
simglucose cohort's is 5.7, while the median (7.8 vs 4.0) already sits inside the gate. The
simulator is a conda project with its own pandas stack. It writes MetaboNet parquet and is not
imported by the trainer. The Swift Loop controller needs macOS; on this machine the controller is
the Python one.

The two are not interchangeable. simglucose generates the glucose. Tidepool's curves interpret a
real or simulated treatment history. A Loop cohort, if it is built, uses simglucose as the body and
the Python Loop controller as the policy, and is scored with the same realism gate.

## Rules for every new arm

Written here, before the next number exists.

- **Primary number.** Validation MARD at 60 minutes on new people, plus the mean over 30, 60, 90 and
  120 minutes. Pooled scores stay in the table and do not decide. The competition's pooled numbers
  ran about 0.2 MARD too good because about half the test people also appear in training.
- **Bar.** A gain over 0.03 MARD against a control that was named before the run. One seed is a
  candidate. A candidate is confirmed by a second seed, or, for the scarce-data arms, by a mean gain
  over 0.03 and the same sign on at least two of three person draws.
- **Control.** Same architecture, loss, context (24 hours unless the arm says otherwise), horizon and
  seed. The only change is the synthetic component under test.
- **Stopping.** The checkpoint that is kept is the one with the best validation MARD, with a patience
  of at least 4 epochs. W41.S1 kept epoch 1 because validation loss bottomed there while MARD on
  synthetic people was still falling. Loss is logged and does not choose the weights.
- **Leakage.** No future basal, bolus or carbohydrate enters the network or the physiological
  rollout inside the horizon. A person parameter is estimated from days strictly before the origin.
  The check is a shuffle of those parameters across people: if the gain survives the shuffle, the
  arm is void, because the number was not person information.
- **Realism, for any arm that trains on simulated people.** The nine-metric gate in
  `src/synthetic/realism.py` passes first as a smoke check. It does not
  establish distribution fit, capacity, or utility. Boluses-per-day at the 90th
  percentile is reported beside it.
- **Slices, always reported, never a substitute for the primary number.** MARD when the current
  glucose is below 70, and MARD in the two hours after a logged carbohydrate. A slice win with an
  overall loss is a slice result.
- **No retune after the forecast.** Generator knobs move only while a realism table is the thing
  being read. Once an arm's MARD is read, that arm stays as it is.

## Phase 1. Close the capped S2008 cohort

Use v5 with seasonal amplitudes at zero. Do not increase v6 amplitudes to manufacture
longitudinal novelty.

1. Confirm the nine-metric smoke gate on the cohort used for training. Record people
   and days; the 16-person long-stay check is not a 200-person audit.
2. Run the missing second-calendar check on representative body-policy cells. Count
   another calendar as a user only if it clears the 1.25 separation rule.
3. Measure real-to-synthetic coverage as well as synthetic-to-real precision.
4. Cap output at qualified cells × measured useful days × 288.

The optional Tidepool Loop-policy cohort runs only if the capped S2008 utility screen
misses and the bolus tail remains the leading hypothesis.

## Phase 2. Pretraining

The model is ConvTransformer, trained from scratch with `uv run glucose metabonet train --model
conv_transformer`. CITRAS is the wrong test: its public weights already solve the scarce-data case,
which is what W41.LA showed. ConvTransformer is the scratch model that matched CITRAS in the
competition once it had a long context. TFT is the reserve if ConvTransformer is awkward to
pretrain; the two are not both run.

The real subsets are the three 27-person manifests already in this folder
(`manifest_fit2pct_s1.json` through `s3`), plus one new draw of 100 fit people. Validation people
stay the manifest's tuning people and are never simulated.

| Arm | Training data | Control | Pass |
|---|---|---|---|
| P1 | Pretrain on the phase-1 cohort until synthetic validation MARD stops improving. Fine-tune on each real subset | The same fine-tune from random initialization | Mean gain over 0.03 on the three 27-person draws, two of three the same sign. The 100-person draw is reported with them |
| P2 | Each batch is half real windows and half synthetic windows. Synthetic people are absent from validation. Run at 27 and at 100 people | Real windows only, same step count | Same bar. This asks whether synthetic days work as extra samples, which is a different question from a warm start |
| P3 | All real windows, plus synthetic windows restricted to glucose below 70, a missed bolus, and the two hours after a large meal | Real windows only | Gain over 0.03 on the below-70 slice and no loss over 0.03 on the overall 60-minute MARD |

Order: P1 first, on one seed. A miss on all three 27-person draws ends P1 without the second seed
and without the 100-person draw. P2 runs only if P1 misses, because a warm start that already works
does not need a mixture experiment to justify the next step, and a warm start that fails is the case
where extra samples are the remaining version of the idea. P3 runs after P1 regardless, because its
claim is about the tails, not about initialization. Full-corpus fine-tuning is not in this phase.
W41.B1 already tied the full corpus, and a scratch model at full data is a competition result, not
a synthetic-data result.

If P1, P2 and P3 all miss on the capped S2008 corpus, general pretraining on this
backend is finished. Continue with Stages 0 and 3–7 of the capacity report: qualify
the py-mgipsim/Hovorka route and use S2017 only as a licensed short-horizon benchmark.
Phase 3 below remains independent and can continue on real parquet.

## Phase 3. The mathematical model as the forecast's baseline

This phase uses the real parquet only. It can run beside phase 1.

The screen is LightGBM, the same setup as `docs/synthetic/FEATURES_v1.md`: new people held out,
person-level bootstrap, one seed, the 0.03 bar. A neural model is trained only after a tree clears
the bar. The smoke's tree was the right screen.

**Step 0, before any learning.** Score the pure Tidepool rollout: at each origin the forecast is
the current glucose plus `projection_channels` at 30, 60, 90 and 120 minutes, population constants
(ISF 50 mg/dL per unit, carb ratio 12 g per unit), events at or before the origin only. Compare it
with persistence. If it is worse than persistence at 60 minutes, do not fit a residual on it. A
baseline that loses to "copy the current value" is too biased, and the work moves to person
parameters.

**M1, residual.** LightGBM predicts the correction to that rollout. At inference the forecast is
the rollout plus the correction. The control is the existing raw-history tree, which predicts the
change from the current glucose. Pass is a gain over 0.03 on new people whose person-bootstrap
interval excludes zero. FEATURES_v1 does not close this arm: that test appended the projection as
another feature and still asked the tree for the full change.

**M2, person parameters, only if step 0 fails or M1 misses.** For each origin, estimate insulin
sensitivity, carb ratio and basal need from the days before the origin. Rebuild the rollout with
those three numbers. The shuffle check above is part of the arm, not a follow-up. The competition's
26 summary statistics from a person's history bought about 0.10 MARD and are the thing M2 has to
beat; a gain that matches them with three physiological numbers is the result, a gain that loses to
them means the value was "any summary of the past" and the physiological story is dropped.

**M3, compartment state, only if M2 clears the bar.** Fit a small set of UVA/Padova parameters
(insulin sensitivity, basal, carb absorption) on the trailing window so the simglucose glucose
matches CGM, and give the tree the fitted plasma insulin, remote insulin and gut glucose at the
origin. Same shuffle check. This is a new estimation problem and is not started off a tree miss.

The network promotion, if a tree passes, is one ConvTransformer with the same inputs as the passing
tree. One seed, then a second only if the first clears 0.03.

## Order

1. Close the capped S2008 audit and second-calendar check.
2. Measure bidirectional embedding precision and coverage for that cohort.
3. Phase 3 step 0 and M1, on the real parquet, in parallel with step 1.
4. P1 if the gate passed.
5. M2 if step 0 failed or M1 missed. P3 either way after P1 is read. P2 only if P1 missed.
6. M3 and the ConvTransformer promotion only along the path whose screen passed.
7. The Loop-controller cohort only if P1 missed and the bolus tail is still the leading realism gap,
   and then one repeat of P1 on that parquet. That repeat is the last pretraining arm.

## Where the code lives

| Piece | Path |
|---|---|
| Generator registry and interface | `src/synthetic/generators/` |
| UVA/Padova S2008 backend | `src/synthetic/generators/uva_padova.py` |
| UVA/Padova experiments | `src/synthetic/uva_padova/` |
| Realism gate | `src/synthetic/realism.py` |
| Tidepool kernels and the projection | `src/synthetic/physio_channels.py` |
| Tree features | `src/synthetic/physio_features.py` |
| Generate, realism, tune, features | `uv run glucose synthetic` |
| Train | `uv run glucose metabonet train` |
| Real vs synthetic windows | `uv run glucose embed compare` |

`simglucose` is the dependency of the registered `uva-padova-s2008` backend. Other
backends must keep their configuration, optional dependencies, probes, and source
identity inside their own backend package.

## Out of this plan

Inpainters, announced future covariates, submission files and cluster orchestration stay out, as in
`AGENTS.md`. So do diffusion, GAN and JEPA pretraining: the competition measured the self-supervised
line and it did not move forecast MARD, and the JEPA encoder remains only the embedding used by
`embed compare`. Exercise and illness stand-ins already exist in v5. Further exercise
physiology waits for a model-family decision and a prespecified event-response miss.
Tidepool's physical-activity metabolism is on an unmerged branch and is not a dependency.
The commercial UVA/Padova simulator is out until there is a license; if one appears, it replaces the
30-patient body and the arms stay the same.
