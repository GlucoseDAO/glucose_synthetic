# Synthetic modeling documentation

For the current project review, start with the
[Milestone 9 report](../research/SYNTHETIC_MODELING.md) and
[review guide](../physiology_review/README.md). The current generator delivery is
[YEARLY_INTERMEDIATE_DATASETS.md](YEARLY_INTERMEDIATE_DATASETS.md), with exact
paths and checksums in its [manifest](YEARLY_INTERMEDIATE_DATASETS.json).

The [recomputed downstream results](../results/historical_response_tests/COMPARISON.md)
include the later KronLSTM experiments. [METHOD.md](../physiology_review/METHODS.md)
separates one-day and streaming models, historical conditional response probes,
and strict forecasting accuracy. [PLAN.md](PLAN.md) retains the development
history; it is not an instruction to start further research.

The [fresh strict past-only comparison](../results/training_comparison/COMPARISON.md)
now evaluates five verified checkpoints on 3,013 matched origins. It confirms
selected response improvements and no forecasting accuracy gain. Historical
conditional measurements remain separate from this new run.

The remainder of this page preserves the earlier W41 smoke experiment. Its
negative result concerns that experiment and its earlier synthetic configuration,
not the later yearly generator audit or every downstream response test.

The [GPU simulator](GPU_SIMULATOR.md) (`synthetic.gpu`) runs the generator's people on the GPU, with imperfect
behaviour by delivery mode, a YAML configuration and realism checks against MetaboNet and Livia's records.
Every addition to the original UVA/Padova model, with the measures for and against it, is in
[ADDITIONS.md](ADDITIONS.md).

## Historical smoke test W41

The next round is specified in [PLAN.md](PLAN.md). This file is the record of the smoke test.
The v3 cohort passes the realism gate v2 missed on meal rise; v4 keeps that glucose and moves the bolus ledger. The version comparison is in [DISTRIBUTION.md](DISTRIBUTION.md). How far two simulated users have to be, and how many days one user is worth, is in [VARIABILITY.md](VARIABILITY.md). The long-stay terms that keep a later day from being a redraw are implemented in the generator and turned on by `generator_config_v5.json`. What they are, and how a month of one user scored, is in [LONG_STAY.md](LONG_STAY.md).

**Short answer.** No. Neither simulated people nor the mathematical-model channels made the one-day
CITRAS forecaster better, and the test is closed. The model channels gained a tree learner 0.025 MARD
(mean absolute relative difference), under the 0.03 bar the test set for itself. Pretraining on a
simulated cohort and then fine-tuning tied the public-weights start on the full corpus (10.293 against
10.295) and did not help on three sets of 27 real people either. Two caveats: the corrected cohort still
failed the realism check on one measure, the glucose rise after a meal, and Anton chose on 2026-10-15
to pretrain anyway; and the pretraining kept its epoch-1 weights, so it was shallow. Dated events are in
[RUN_LOG.md](RUN_LOG.md).

## The question

Can simulated type 1 people, or a mathematical model of glucose metabolism, help a forecaster that
reads one day of history? The forecaster is CITRAS-FM, fine-tuned from its public weights on 24 hours
(288 five-minute steps) of glucose, basal, bolus and carbohydrates, with no future covariates, no
inpainting and no announced meals. Anton approved on 2026-10-14 that this smoke test skips the full
corrected-iLet monitor and leaves out AI-READI and the iLet pool, and that any running inpainter or
future-covariate arm may be interrupted for it. Numbers are validation MARD on the manifest's tuning
people, so a difference under about 0.03 is not a result.

## What has been measured

| Question | Answer | Where |
|---|---|---|
| Do the model channels carry information beyond raw history (trees, 80 new people) | Slightly. Mean MARD 19.11 for raw history and 19.08 with the past-aligned channels: 0.025 better, interval -0.041 to -0.008. Under the 0.03 bar, so the CITRAS code for them (W41.4) and its arms were closed by the rule written beforehand | [FEATURES_v1.md](FEATURES_v1.md) |
| Does CITRAS-FM accept more than three observed covariates | Yes, it ran with 0, 3, 4 and 7 | [CITRAS_WIDTH_PROBE.md](CITRAS_WIDTH_PROBE.md) |
| Did the first simulated cohort look like real people | No. It failed on carbohydrates per day (245 g against a real band of 37 to 185) and on time above 250 (0.5% against 1.1 to 15.6%), and ran too well controlled | [REALISM_v1.md](REALISM_v1.md) |
| The control: CITRAS-FM fine-tuned on the real corpus (W41.A) | 17.30 MARD at 60 minutes, validation. It trained the default 12-step head and took 3 h 8 min | `ARMS.md` row W41.A |

## The second round

| Job | What it did | Wrote here |
|---|---|---|
| W41.1b | Searched the corrected generator's knobs for 30 trials against real people, simulated 500 people for 14 days, checked realism | `generator_config_v2.json`, `TUNING_v2.json`, `REALISM_v2.md` |
| W41.LA | Low-data control: fine-tuned on 27 random real people, three subsets, from the public weights | `SMOKE_low.md` |
| W41.S1 | Pretrained once on the second cohort, run although the realism gate did not pass | |
| W41.LB | The low-data runs again from W41.S1's weights | `SMOKE_low.md` |
| W41.B1 | The full-corpus fine-tune from W41.S1's weights, matched to W41.A | `SMOKE_v1.md` |

**Why a low-data regime.** CITRAS-FM is already pretrained on a large body of series and W41.A
fine-tunes it on about 12 million real windows, so a synthetic start has little to add at full data. It
has the best chance to matter when real data is scarce, which is the standard setting for showing the
value of synthetic pretraining. 27 people is 2% of the fit people. Three random subsets are used
because one subset of 27 is noisy. This was added before any pretraining result exists, and it is
reported next to the full-data pair, not instead of it.

## What was changed in the simulator, and why

The first cohort's defects were found by comparing it with real people, so each fix answers a measured
gap. People now log only part of their meals (real carbohydrate columns are incomplete), under-dose
(real glucose runs higher than a perfectly dosed simulation), and a share of the automated-delivery
people also give small automatic boluses (real people have a median of about eight boluses a day and a
tail to 60). The priors on carbohydrate counting error, missed boluses and glucose targets are wider.
The search itself had a flaw: every trial used a different random seed, so two trials differed by
which virtual people were drawn as much as by their knobs. It now uses one seed, scores the spread
between people as well as the medians, takes shrinking steps and knows the new knobs.

## Decision rules, written before any new number is read

- **Realism gate (unchanged).** The synthetic median must fall inside the real 10th to 90th percentile
  band for nine metrics: mean glucose, coefficient of variation, time in range 70-180, time below 70,
  time above 250, mean absolute change per step, carbohydrates per day, total daily insulin and the
  median glucose rise after a meal. Anton asked that pretraining run either way, so the verdict is
  reported beside every pretraining result and does not hold the arms.
- **Full-data pair.** W41.B1 against W41.A, same recipe, seed 42, on validation MARD over the 12 forecast
  steps and at 60 minutes. A difference over 0.03 is a candidate result and earns a second seed of both.
- **Low-data pairs.** W41.LB against W41.LA on each of the three subsets. A result needs a mean
  improvement over 0.03 MARD and agreement in at least two of the three subsets.
- **Also reported, because a pretrained start can change speed without changing the end.** Validation
  MARD after the first and second epoch of each pair.
- **Everything is reported, whatever it shows.** The grant text states these rules and the outcomes,
  including a null or a worse result. No arm is rerun with new settings after its number is seen.

## What the simulation leaves out

This section records the W41 generator state. Later v5 work added exercise and
illness stand-ins; see [LONG_STAY.md](LONG_STAY.md) for current S2008 limits.

simglucose is a type 1 model with 30 published patients. The cohort jitters only the parameters that
act away from the fasting steady state, so each person rests at their published basal rate. Variety
comes from behaviour. Not simulated: exercise, illness, stress, a daily rhythm in insulin need, sensor
warm-up and compression lows. Real people have all of them, and a model pretrained here has never seen
them. If pretraining does not help, a missing physiological effect of this kind is a likelier reason
than the idea itself, and the report should say which of these gaps is the largest.

## Code

| File | Role |
|---|---|
| `src/synthetic/physio_channels.py` | The four model channels as kernels of Tidepool's insulin and carbohydrate curves; past-only by construction |
| `src/synthetic/physio_features.py` | Raw and model features for the tree check |
| `src/synthetic/generators/` | Backend interface and registry used by model-agnostic orchestration |
| `src/synthetic/generators/uva_padova.py` | The simglucose S2008 backend and its behaviour knobs (`Tuning`) |
| `src/synthetic/uva_padova/` | S2008-only variability and long-stay experiments |
| `src/synthetic/realism.py` | Per-person summaries and the realism gate |
| `src/synthetic/` | `uv run glucose synthetic`: `generate`, `realism`, `tune`, `features`, `lowdata-manifest` and `report` |
| [scripts/w41_lowdata.sh](../../../../scripts/w41_lowdata.sh) | The three low-data fine-tunes of one kind |
| `manifest_fit2pct_s1.json` to `_s3.json` (this folder) | The manifest with 27 of the 1,356 fit people, three draws, the same validation people |

To add a synthetic model, implement the operations in
`synthetic/generators/base.py`, register one canonical name in
`synthetic/generators/registry.py`, and keep model-specific configs, dependencies,
tests, and probes with that backend. Emit the existing MetaboNet parquet contract;
the realism, embedding, and forecasting tools then remain shared.

Twenty-one unit tests cover the kernels (checked against Tidepool's own package), the features
(including that nothing after a step reaches it) and the generator's knobs.

## Status

| Job | State |
|---|---|
| W41.1, W41.2, W41.3, W41.A | delivered and read (above) |
| W41.1b | finished: the gate is still not passed, but only the meal rise is outside the real band (median 64.6 against 28.0 to 63.0); `REALISM_v2.md` |
| W41.S1 | finished: early-stopped at epoch 4; its kept checkpoint is epoch 1, chosen by validation loss |
| W41.LA, W41.LB | finished and read: no effect (see below and `SMOKE_low.md`) |
| W41.B1 | finished and read: no effect against W41.A (see below and `SMOKE_v1.md`) |

**Synthetic pretraining does not help at full data either.** Fine-tuned on the whole corpus from the
synthetic pretraining, CITRAS scored 10.293 validation MARD against 10.295 from the public weights, and
17.31 against 17.30 at 60 minutes, so the full-data pair is a tie and earns no second seed. The
pretrained start was ahead by about 0.1 after the first epoch and level by the second.

**Synthetic pretraining does not help when real data is scarce.** On three random sets of 27 real
people, starting from the synthetic pretraining changed validation MARD by -0.03, +0.11 and +0.01,
which averages slightly worse, with only one set of three better; the rule above needs a mean gain
over 0.03 and two sets of three. The first two epochs were not faster either. The pretraining these
runs started from is shallow: W41.S1 stopped at epoch 4 and kept its epoch-1 weights, because its
validation loss bottomed there while its MARD on synthetic people kept falling. By the rule above
the arms are not rerun with other settings.
