# What the competition preparation taught us about glucose forecasting models

This is the kept summary of the MetaboNet competition work. The wave ledgers, submission files, and orchestration docs are gone. A few sentences still name those files; the numbers in the tables are the part that matters.

This report states what the team found while preparing for the MetaboNet competition, for a reader who was not
in those sessions. It covers forecasting models only. Inpainting models, which read the glucose after a gap,
were measured separately and are not part of this tree.

It was compiled on 2026-10-14 from the docs under `docs/metabonet/`, the arms ledger `results/ARMS.md` and
`results/leaderboard.csv`. Nobody re-ran anything for it, and the ledger is 1.8 MB, so some rows were read by
search and not end to end. Where a claim rests on one training run, or on the team's own reasoning and not on a
measurement, the text says so. Arm ids such as W24.35 point to the ledger row that holds the evidence.

## The short answer

Almost everything that moved the score was cheap. Training on the board's own metric, giving the model the
insulin and carbohydrates of the past, and giving it one to three days of history did most of the work.
Averaging models from different families added a little more. Pretraining, larger models, new architectures,
person-specific conditioning and longer training each gained 0.1 or less, and several of those gains sit below
the 0.03 that two identical runs differ by, so they are absent and not small.

The metric throughout is MARD, the mean absolute relative difference between forecast and true glucose, in
per cent, where lower is better. Figures are at the 60-minute horizon unless the text says "average", which
means the mean over the 30, 60, 90 and 120-minute horizons that the board and the annual competition rank on.
The best enterable result, an equal-weight blend of four refit models (W24.35), reaches 15.28 at 60 minutes and
16.05 on the average. The goal of getting below 15 without leaked inputs was not met.

## Where the models ended up

| Model | MARD at 60 minutes | What it is |
|---|---|---|
| Repeat the last value | 21.3 | The floor every model must beat. |
| LightGBM | 17.8 | A gradient-boosted tree baseline. |
| The starting model, SugarOne, trained on squared error | 18.5 | The model we were given. |
| Pretrained foundation models used without fine-tuning | about 18.5 | CITRAS and Chronos-2 as published. |
| SugarOne, SugarJepa2, NHITS, TCN and similar, trained on MARD | 16.2 to 16.7 | Small models with a day or less of history. |
| TFT, CITRAS, ConvTransformer and Chronos-2 with 48 to 72 hours of history | 15.7 to 15.8 | Past-only inputs. |
| The same models told the carbohydrates announced for the forecast window | 15.45 to 15.5 | Admissible only if they pass the withheld-covariate gate below. |
| Equal-weight blend of CITRAS and TFT refits (W24.35) | 15.28 | The best enterable row. |

TFT is the Temporal Fusion Transformer, a forecasting network trained from scratch. CITRAS is a pretrained
time-series foundation model that we fine-tuned. A refit is a second training run on a larger share of the
training people's time.

## What mattered, largest effect first

1. **The loss function was the largest single lever.** Training on MARD directly instead of squared error gained
   0.9 to 1.6 across six model families. It also cut the spread between seeds from 0.16 to 0.01 for CITRAS.
   The price is a bias of about 8 mg/dL towards low predictions, and about half of the gain is that constant
   offset. This is the measured objective-bias study in `archive/research/OBJECTIVE_BIAS.md`.
2. **Past insulin and carbohydrates are worth a lot.** Giving CITRAS the past basal, bolus and carbohydrate
   record gained 0.80 under the MARD loss (W5.10). Families that ignore carbohydrates, such as SugarOne, or are
   misled by them, such as SugarJepa2 and TabPFN, fell behind.
3. **Announced future bolus and basal are leakage, and this is the most important data finding.** About 85 per
   cent of the corpus comes from closed-loop pumps, where the controller computes the next doses from the
   glucose we are trying to forecast. A model told those future doses scored 9.8 to 14.4, which is a function of
   the answer. The corpus has no column that separates a meal bolus from a controller correction (W24.C), so the
   leak cannot be filtered out. Every row that announces future basal or bolus is labelled an upper bound and
   was never submitted (W24.13, W24.14, W27.4, W27.5s, W27.6).
4. **Announced future carbohydrates are real but fragile.** They gain 0.27 to 0.29 on CITRAS, TFT and the
   ConvTransformer, and nothing on TCN. A model trained without announcement dropout got worse when the
   announcement was withheld. The team therefore admits a conditional model only if its withheld twin, the same
   checkpoint scored with the announcement removed, is within 0.01 of a matched past-only floor at all four
   horizons. Every model trained with no announcement dropout failed that gate and every model trained with a
   dropout of 0.5 passed it. A wrong announcement costs 2.6 to 3 times as much as a missing one. The gate is
   defined in `WITHHELD_COVARIATE_GATE.md` and `METHODOLOGY.md` section 5.2.
5. **History helps up to about three days and then flattens.** CITRAS without announcements scored 16.11, 15.90,
   15.80 and 15.79 at 24, 48, 72 and 96 hours (W5.5, W22.1, W22.2, W24.17). SugarOne peaks at 24 hours. Most of
   the foundation model's edge over scratch-trained models turned out to be cheap long context, not pretraining.
6. **A model trained from scratch matched the pretrained foundation model at equal context.** Pretraining was
   worth about 0.24 against NHITS and NBEATSx and nothing against the TFT or the ConvTransformer
   (`models/FOUNDATION_MODELS.md` section 1.2).
7. **Local processing before attention helps.** A multiscale convolution stem beat a pointwise stem by 0.23 in
   the ConvTransformer (W27.3b against W27.2). This rests on one seed per arm.
8. **Blending across families was the one reliable late gain.** An equal-weight blend gained about 0.2 over its
   best component, and a blend inside the CITRAS family gained 0.07 (W24.27 to W24.35). Learned weights and
   per-row model selection recovered about 0.007 of roughly 2.0 apparent oracle headroom, because the models'
   errors are 0.96 to 0.98 correlated (W28.2 to W28.7).

## What did not work, and why

- **JEPA and other self-supervised pretraining.** The encoder pretrained with a joint-embedding predictive
  objective bought 0.05 or less on forecasting (W5.9, W21.2). At 72 hours the random-initialisation pair beat the
  pretrained pair by 0.13, inside the 0.16 bar the rule set (W21.81b and c against W21.88 and 88b). The
  pretrained latent held almost nothing about the future that the past did not already give. Several collapse
  modes appeared, including an encoder that emitted only its positional table, and the pretraining metrics did
  not predict forecast quality. The family-level rule closed the line as an accuracy lever. Anton kept it open
  for personalization and explainability on 2026-09-23. The full reading is in `models/jepa/END_TO_END.md`.
- **Scale and training length.** Three times the epochs (R.32), twice the width (R.33), a sixth block (0.14
  worse, W16.4), stride 1 against stride 6 (W24.7) and 18 epochs against 12 (W24.23) all gave nothing.
- **Extra data through refitting.** A fresh fine-tune on the larger pool gained 0.03 to 0.05 and a warm start
  gained 0.00 to 0.04. Data and extra updates were never separated, because the control arm W24.21 failed.
- **Person conditioning.** Twenty-six summary statistics from the person's own history bought about 0.10 (W30.2).
  Learned person vectors, recorded traits and per-person fine-tuning did not beat them. Fine-tuning on a
  person's days lowered the absolute error but raised MARD, because it trained on absolute error and not on MARD.
- **Other families.** TabPFN scored 17.06 fine-tuned and 25.77 in context. The t0 model tied CITRAS at eight
  times the GPU time. LoRA never beat a full fine-tune. WorldTS gained 0.19 in a small pilot and lost to its
  control at scale (R.12, R.40). Zeus and Toto were not competitive on the iLet cohort. Zero-shot-only models
  were rejected for having no fine-tuning path, and the Mamba, xLSTM and diffusion ideas were judged by reading
  only, with no arm run.
- **The shifted-attention borrow.** Feeding the model a stream of insulin and carbohydrates still acting at each
  predicted step bought 0.03 (W16.6b), so it has no effect unless there is a genuinely announced future.
- **Static metadata.** The four metadata arms tied at 15.63 because the zero-initialised output layer never
  moved, so the question is untested and not answered (W25.1 to W25.4, `METADATA_WIRING_AUDIT.md`).

## What we learned about the data and the evaluation

- **Pooled scores are optimistic.** About half of the test people also appear in the training file, so pooled
  numbers run about 0.2 too good. The annual competition scores new people only, so the new-people column is the
  one to quote. For example W24.35 scores 15.28 pooled and 15.45 on new people.
- **The cohort gap is large.** The best sandbox model scores about 15.5 on the sandbox but about 18.1 on the
  iLet cohort's own days, and 18.5 to 19.4 on the corrected iLet sample of 88 people. That cohort is the annual
  one, so sandbox scores flatter what the annual task looks like (`results/ADDITIONAL_EVAL.md`).
- **The public board leaks.** Its 60-minute target can be recovered from the test inputs, so a MARD below sensor
  error, which is 8 to 9 per cent, indicates leakage (`METHODOLOGY.md` section 7).
- **Targets and windows were contaminated in several ways.** Windows whose history and target are all zero made
  up 1.4 per cent of the cached training windows (`ZERO_TARGET_AUDIT.md`). About 4,200 of 25,000 validation
  targets were missing from the raw record, and over half of those matched only a carried-forward value, which
  favoured persistence and hid an excess error of 1.8 to 2.6 around treatment events (W29.F, W29.T).
- **Training and serving disagree about announcements.** Training reads an unannounced carbohydrate step as
  missing and serving reads it as a declared zero on about 71 per cent of board origins. Every gate result was
  measured across that mismatch and it was never repaired (W24.A).
- **Where models fail.** Error grows with horizon, from about 9 at 30 minutes to 21 at 120. Below 70 mg/dL the
  relative error is 45 to 70 per cent, and windows with recorded insulin or carbohydrate events run 3 to 4
  points worse. Insulin-delivery algorithm matters: in an early squared-error comparison the board MARD spanned
  6.1 points between algorithms, and that table was not redone for MARD-trained models.
- **Little else carried signal.** Wearable heart rate and steps exist on under 1 per cent of rows, and no arm
  tested clock features. A day of glucose tells a child from an adult and cannot tell a 45-year-old from a
  70-year-old (`GLUCOSE_AGE.md`).

## Process lessons the team recorded

Several numbers that looked like results were artefacts, and each cost time:

- **Epoch counts differed between trainers.** One trainer's epoch is 12.2 million windows and another's is 2
  million, so an apparent "cost of 24 hours" of history was really a difference in exposure, and the verdicts
  were withdrawn (`METHODOLOGY.md` section 4).
- **The "naive" baselines were one fitted model under three labels.** They were caught only because they scored
  identically.
- **Early stopping hid effects.** A patience of 2 or 3 stopped pretrained runs early and cost 0.20 to 0.25.
- **Re-recording a leaderboard row blanked 28 provenance columns** while printing the right numbers. The
  recorder now refuses that by default.
- **Duplicated controls wasted about 107 GPU-hours** before the 2026-10-04 rule that an arm is read against a
  finished run whenever one can serve.
- **Operational losses** included a CPU-only job that locked the machine, a `uv sync` that threatens running
  jobs, and cards taken by another user on `gpu12`. These are written up in `CLAUDE.md`.

## Timeline

| Dates | What happened |
|---|---|
| 2026-09-13 to 09-14 | First cluster night. The MARD loss, covariates and blending took the board from 17.71 to 15.99, and the board's target leak was found. |
| 2026-09-15 to 09-18 | The pretraining null, and the context ladder (waves 16 and 22). |
| 2026-09-18 to 09-22 | The four-day sprint (wave 24) and the ConvTransformer wave (wave 27). Waves 28 and 29 ran off-board. |
| 2026-09-23 | Finalists fixed and the withheld-covariate gate bar set. |
| 2026-09-23 to 09-28 | The person-vector wave (wave 30) and the masked simulation (wave 32). |
| 2026-10-03 to 10-05 | Final blends and continuations. The annual deadline was 2026-10-05, 23:59 AoE. |
| 2026-10-06 onward | The scaling slate (R.28 to R.49). |

## What this report cannot say

- **No annual score is recorded.** `docs/OPEN_QUESTIONS.md` Q1 notes that nobody wrote down whether a file was
  uploaded or what it scored, so every number above is a sandbox or iLet proxy.
- **Several conclusions rest on one seed per arm,** notably the stem result and the CITRAS against TFT
  comparisons. With a noise floor of 0.03 to 0.15 depending on the family, a gap under 0.1 on one seed is weak.
- **Some ledger verdicts were read from the first part of a long row** and may be qualified further down.
- **The 48 and 33 per cent known-person shares come from `CLAUDE.md`** and were not re-checked here.
