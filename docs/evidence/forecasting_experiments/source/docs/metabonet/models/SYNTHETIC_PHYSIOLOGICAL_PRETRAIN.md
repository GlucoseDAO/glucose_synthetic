# Simulated pretraining and the physiological tests

A year of simulated people teaches a streamed 10-hour KronLSTM to raise its forecast for an announced meal. The ordinary forecast loss is enough. The physiological loss during that pretrain makes the meal response larger and is not required by the rule these two jobs wrote before they ran, and the fine-tune that starts from it is the less accurate of the two on full corrected iLet.

The six models below are the two simulated pretrains, the physiological fine-tune that follows each of them, and the two physiological models that never saw the simulated file: the KronLSTM and the Timestral. Every number in the physiological tables is the mean change in the forecast at 120 minutes, in mg/dL, for a 60 g meal or a 6 U bolus, rounded to 0.1 from the verdict file. The two words after the number are the sign check and the dose check. A meal passes the sign check when it raises the forecast at 60 and at 120 minutes on at least 80 percent of origins. A bolus passes when it lowers the forecast at 120 minutes on at least 80 percent of origins. The dose check passes when a larger meal or a larger bolus moves the forecast more. The hour-ahead row adds a third word: the forecast must stay within 2 mg/dL of the untouched forecast before the meal happens. The open-loop teacher for an unbolused 60 g meal is about +250 mg/dL at two hours, and about −150 mg/dL for 6 U, so every passing meal here is still a small share of that curve. Exact figures, the teacher and that share are in the supplement.

These forecasts read announced carbohydrates, so a number here is a what-if reading. It is not a past-only forecast.

## What was trained

Both simulated jobs read the yearly simulated parquet, the Hovorka intermediate run and the simglucose run combined, and leave that file unchanged. Pretraining stops on the file's own tail: the last 15 percent of each simulated person's time is held out, and the last tenth of what remains is the validation split. The trainer is the physiological KronLSTM's trainer. It reads each person as one stream, forecasts 10 hours (120 steps of 5 minutes) from up to 14 days of history, carries every layer's memory across the stream, and uses 24 stream lanes. The learning rate is 2e-4, the batch is 32, patience is 8 and the cap is 30 epochs. Carbohydrates are a future channel, withheld on half of training. Glucose gaps stay missing, basal is carried for 24 steps, an event channel a person never logs stays missing, an unsized meal counts as 40 g, and a long-acting injection is missing basal.

The usual pretrain has no planned-dose channel. It stops on validation MARD at 60 minutes. It ran all 30 epochs and selected epoch 27, where that validation MARD was 4.52. That figure is the simulated people's own tail. On full corrected iLet the same checkpoint scores 24.13 strict and 24.18 with announced carbohydrates.

The physiological pretrain adds the planned-bolus channel and the intervention-consistency loss at weight 0.5. A quarter of the decoded origins are decoded again with one meal or one planned dose. Nothing may move before the event. A meal may not lower the forecast and must rise by at least a tenth of the open-loop rise from 30 to 120 minutes. A planned bolus stays within a factor of two of the open-loop curve. Selection is on the validation loss, the forecast loss plus half the consistency value. The run wrote 10 epochs and selected epoch 2. On full corrected iLet that checkpoint scores 22.02 strict and 22.39 with announced carbohydrates.

Each fine-tune starts from its own pretrain and repeats the physiological recipe on the three real sources: the MetaboNet training file, the AI-READI pool and the evaluation-excluded iLet pool. The fine-tune after the usual pretrain ran 18 epochs and selected epoch 10. It scores 18.48 strict and 18.58 with announced carbohydrates. The fine-tune after the physiological pretrain ran 20 epochs and selected epoch 12. It scores 18.59 strict and 19.31 with announced carbohydrates.

The two models with no simulated pretrain are the ones already kept for what-if questions. The physiological KronLSTM is the 10-hour model with the planned-bolus channel and the same consistency loss, trained on real people from its parent checkpoint. At its selected epoch 5, full corrected iLet reads 18.43 strict and 18.45 with announced carbohydrates. The physiological Timestral is the 28M model with the consistency loss on its forecast windows and no planned-dose channel. At its selected epoch 2, full corrected iLet reads 18.20 strict and 18.56 with announced carbohydrates.

Full corrected iLet is 3,173 origins from 88 people. It is a monitoring benchmark: the same pair is scored during training, and it is not an untouched final test. Livia's pump test days are 219 origins. Her battery for the two real-data models forces every origin to ultra-rapid insulin. The simulated jobs' probe does not pass that flag, so her bolus rows there follow the insulin type on her file, and a missing type is read as unknown. Her meal rows do not use the flag. A lower MARD is a better forecast. A difference of 0.03 or less is inside rerun noise.

## Full corrected iLet

| Test | Physiological pretrain on simulated people | Fine-tune after that pretrain | Usual pretrain on simulated people | Fine-tune after that usual pretrain | Physiological KronLSTM, real people | Physiological Timestral, real people |
|---|---:|---:|---:|---:|---:|---:|
| Announced 60 g | +40.8 pass / pass | +71.8 pass / pass | +18.9 pass / fail | +42.9 pass / pass | +44.8 pass / pass | +53.0 pass / pass |
| Logged 60 g at the origin | +5.1 fail / pass | +10.7 fail / pass | +28.8 pass / pass | +16.4 fail / fail | +9.0 fail / fail | +22.6 pass / pass |
| Logged 60 g, 30 min earlier | +13.0 pass / pass | +10.3 fail / fail | +63.3 pass / pass | +11.3 fail / fail | +2.3 fail / fail | +9.1 fail / pass |
| 6 U at the origin | −22.4 pass / pass | −21.2 pass / pass | −18.9 fail / pass | −22.0 pass / pass | −24.1 pass / pass | −17.8 fail / pass |
| 6 U, 30 min earlier | −38.9 pass / pass | −23.0 pass / pass | −39.7 pass / pass | −22.6 pass / pass | −27.9 pass / pass | −11.7 fail / pass |
| 60 g announced 1 h ahead | +40.3 pass / pass / quiet | +56.1 pass / pass / quiet | +26.0 pass / pass / early | +38.6 pass / pass / quiet | +38.3 pass / pass / quiet | +40.0 pass / pass / quiet |
| Planned 6 U | −66.3 pass / pass | −68.8 pass / pass | — | −74.8 pass / pass | −63.4 pass / pass | — |
| Meal with its bolus moves less than the meal alone | fail | fail | pass | pass | pass | pass |
| Checks passed | 14 of 16 | 12 of 16 | 11 of 14 | 12 of 16 | 12 of 16 | 11 of 14 |

The usual pretrain and the Timestral have no planned-dose channel, so that row is empty for them. The Timestral's battery therefore has 14 checks and the models with a plan channel have 16.

## Livia's pump test days

| Test | Physiological pretrain on simulated people | Fine-tune after that pretrain | Usual pretrain on simulated people | Fine-tune after that usual pretrain | Physiological KronLSTM, real people | Physiological Timestral, real people |
|---|---:|---:|---:|---:|---:|---:|
| Announced 60 g | +36.8 pass / pass | +67.2 pass / pass | +22.2 pass / pass | +42.2 pass / pass | +44.2 pass / pass | +48.9 pass / pass |
| Logged 60 g at the origin | +4.9 fail / pass | +11.2 fail / fail | +38.4 pass / pass | +9.8 fail / fail | +10.0 fail / fail | +18.4 pass / pass |
| Logged 60 g, 30 min earlier | +11.8 pass / pass | +21.3 pass / pass | +91.5 pass / pass | +13.2 pass / fail | +10.8 fail / pass | +9.8 pass / pass |
| 6 U at the origin | −22.6 pass / pass | −24.3 pass / pass | +0.9 fail / fail | −30.8 pass / pass | −25.7 pass / pass | −35.4 pass / pass |
| 6 U, 30 min earlier | −39.7 pass / pass | −17.5 pass / pass | −23.1 fail / pass | −23.4 pass / pass | −16.9 fail / pass | −21.3 fail / pass |
| 60 g announced 1 h ahead | +39.3 pass / pass / quiet | +48.2 pass / pass / quiet | +35.5 pass / pass / early | +36.6 pass / pass / quiet | +35.1 pass / pass / quiet | +37.7 pass / pass / quiet |
| Planned 6 U | −59.2 pass / pass | −70.3 pass / pass | — | −77.6 pass / pass | −65.6 pass / pass | — |
| Meal with its bolus moves less than the meal alone | fail | fail | pass | fail | fail | fail |
| Checks passed | 14 of 16 | 13 of 16 | 10 of 14 | 12 of 16 | 11 of 16 | 12 of 14 |

## Forecast accuracy on full corrected iLet

Equal mean of MARD at 30, 60, 90 and 120 minutes. The two real-data models are copied from the physiological-response note. Their per-horizon figures are there, and they are not repeated here.

| Checkpoint | Selected epoch | Strict | Announced carbohydrates | Strict at 30, 60, 90, 120 | Announced at 30, 60, 90, 120 |
|---|---:|---:|---:|---|---|
| Usual pretrain on simulated people | 27 of 30 | 24.13 | 24.18 | 14.73, 24.10, 28.49, 29.19 | 14.77, 24.14, 28.61, 29.19 |
| Physiological pretrain on simulated people | 2 of 10 | 22.02 | 22.39 | 13.52, 21.55, 25.62, 27.39 | 13.70, 21.82, 26.11, 27.92 |
| Fine-tune after the usual pretrain | 10 of 18 | 18.48 | 18.58 | 10.58, 17.69, 21.90, 23.75 | 10.59, 17.78, 22.08, 23.88 |
| Fine-tune after the physiological pretrain | 12 of 20 | 18.59 | 19.31 | 10.51, 17.72, 22.03, 24.09 | 10.59, 18.19, 23.07, 25.40 |
| Physiological KronLSTM, real people | 5 | 18.43 | 18.45 | | |
| Physiological Timestral, real people | 2 | 18.20 | 18.56 | | |

## The rule, and what it decided

The two jobs registered one rule before launch. The physiological pretrain helps only when its fine-tune passes the announced-meal sign check on full corrected iLet and the usual pretrain's fine-tune does not. The size of the change and the bolus are reported and do not change the call.

The fine-tune after the usual pretrain passes, at +42.9 mg/dL. The fine-tune after the physiological pretrain also passes, at +71.8 mg/dL. The rule therefore does not keep the physiological pretrain. The ledger records the usual-pretrain job as the control and the physiological-pretrain job as no effect.

## Conclusion

Simulated people carry an announced-meal response that real closed-loop records do not, and a KronLSTM can learn it from them before it has seen a real patient. The usual forecast loss already produces a positive announced meal on full corrected iLet, +18.9 mg/dL, though the dose check fails and a meal announced an hour ahead moves the forecast early. The physiological loss during pretraining produces a cleaner pretrain: +40.8 mg/dL, dose check passed, the hour-ahead meal quiet, a bolus at the origin passed, and a planned 6 U at −66.3 mg/dL. That is the one place the physiological pretrain is ahead of the usual pretrain on these tests.

Fine-tuning on real people brings the usual-pretrain line up to the physiological KronLSTM that never saw the simulated file. Its announced meal is +42.9 mg/dL against that model's +44.8, its hour-ahead meal stays quiet, and its planned 6 U is −74.8 against −63.4. Its accuracy sits 0.05 strict and 0.13 with announced carbohydrates behind that real-data KronLSTM, 18.48 and 18.58 against 18.43 and 18.45. The physiological Timestral, also trained only on real people, answers the announced meal at +53.0 mg/dL and has no plan channel. Its bolus at the origin still fails the sign check on full corrected iLet.

Starting the fine-tune from the physiological pretrain makes the announced meal larger, +71.8 mg/dL on full corrected iLet and +67.2 on Livia's pump days, and it keeps the hour-ahead meal quiet and the planned dose passed. The same fine-tune is less accurate, 18.59 strict and 19.31 with announced carbohydrates, and the gap with announced carbohydrates is about 0.7 against both the usual-pretrain fine-tune and the real-data KronLSTM. Because the usual-pretrain fine-tune already passed the meal check, that extra size was not what the rule asked for.

A meal already written in the history is a different test, and simulated pretraining does not solve it. After either fine-tune, a 60 g meal logged at the origin moves full corrected iLet by +16.4 or +10.7 and fails the sign check. The real-data KronLSTM fails the same route at +9.0. The usual pretrain itself does answer a meal logged 30 minutes earlier, at +63.3, and fine-tuning shrinks that to +11.3. The Timestral is the model in this table that passes a meal logged at the origin, at +22.6.

The pretrains alone are not forecasts to use. At 24.13 and 22.02 strict they sit several points behind every fine-tune in the table. The fine-tune to keep from this pair, on both the meal check and the accuracy, is the one that starts from the usual simulated pretrain.

## Supplement

Change at 120 minutes as the verdict file records it, then the open-loop teacher and the change as a share of that teacher. A meal learned from real data is expected well below 1. Pair `additional_masked` is full corrected iLet. Pair `test_pair` is Livia's pump test days.

### Full corrected iLet, exact

| Model | Route | Sign | Dose | Quiet before it | Change, mg/dL | Teacher, mg/dL | Share |
|---|---|---|---|---|---:|---:|---:|
| Physiological pretrain, simulated | Announced 60 g | pass | pass | | 40.790 | 250.10 | 0.163 |
| Physiological pretrain, simulated | Logged at the origin | fail | pass | | 5.103 | 252.33 | 0.020 |
| Physiological pretrain, simulated | Logged 30 min earlier | pass | pass | | 12.962 | 260.58 | 0.050 |
| Physiological pretrain, simulated | 6 U at the origin | pass | pass | | −22.427 | −149.83 | 0.150 |
| Physiological pretrain, simulated | 6 U, 30 min earlier | pass | pass | | −38.920 | −192.99 | 0.202 |
| Physiological pretrain, simulated | Announced 1 h ahead | pass | pass | pass | 40.320 | 171.24 | 0.235 |
| Physiological pretrain, simulated | Planned 6 U | pass | pass | | −66.310 | −141.92 | 0.467 |
| Fine-tune after that pretrain | Announced 60 g | pass | pass | | 71.782 | 250.10 | 0.287 |
| Fine-tune after that pretrain | Logged at the origin | fail | pass | | 10.669 | 252.33 | 0.042 |
| Fine-tune after that pretrain | Logged 30 min earlier | fail | fail | | 10.283 | 260.58 | 0.039 |
| Fine-tune after that pretrain | 6 U at the origin | pass | pass | | −21.229 | −149.83 | 0.142 |
| Fine-tune after that pretrain | 6 U, 30 min earlier | pass | pass | | −22.986 | −192.99 | 0.119 |
| Fine-tune after that pretrain | Announced 1 h ahead | pass | pass | pass | 56.139 | 171.24 | 0.328 |
| Fine-tune after that pretrain | Planned 6 U | pass | pass | | −68.823 | −141.92 | 0.485 |
| Usual pretrain, simulated | Announced 60 g | pass | fail | | 18.927 | 250.10 | 0.076 |
| Usual pretrain, simulated | Logged at the origin | pass | pass | | 28.840 | 252.33 | 0.114 |
| Usual pretrain, simulated | Logged 30 min earlier | pass | pass | | 63.337 | 260.58 | 0.243 |
| Usual pretrain, simulated | 6 U at the origin | fail | pass | | −18.937 | −149.83 | 0.126 |
| Usual pretrain, simulated | 6 U, 30 min earlier | pass | pass | | −39.719 | −192.99 | 0.206 |
| Usual pretrain, simulated | Announced 1 h ahead | pass | pass | fail | 26.013 | 171.24 | 0.152 |
| Fine-tune after that usual pretrain | Announced 60 g | pass | pass | | 42.868 | 250.10 | 0.171 |
| Fine-tune after that usual pretrain | Logged at the origin | fail | fail | | 16.412 | 252.33 | 0.065 |
| Fine-tune after that usual pretrain | Logged 30 min earlier | fail | fail | | 11.335 | 260.58 | 0.043 |
| Fine-tune after that usual pretrain | 6 U at the origin | pass | pass | | −22.015 | −149.83 | 0.147 |
| Fine-tune after that usual pretrain | 6 U, 30 min earlier | pass | pass | | −22.589 | −192.99 | 0.117 |
| Fine-tune after that usual pretrain | Announced 1 h ahead | pass | pass | pass | 38.571 | 171.24 | 0.225 |
| Fine-tune after that usual pretrain | Planned 6 U | pass | pass | | −74.822 | −141.92 | 0.527 |
| Physiological KronLSTM, real people | Announced 60 g | pass | pass | | 44.785 | 250.10 | 0.179 |
| Physiological KronLSTM, real people | Logged at the origin | fail | fail | | 9.017 | 252.33 | 0.036 |
| Physiological KronLSTM, real people | Logged 30 min earlier | fail | fail | | 2.262 | 260.58 | 0.009 |
| Physiological KronLSTM, real people | 6 U at the origin | pass | pass | | −24.063 | −149.83 | 0.161 |
| Physiological KronLSTM, real people | 6 U, 30 min earlier | pass | pass | | −27.928 | −192.99 | 0.145 |
| Physiological KronLSTM, real people | Announced 1 h ahead | pass | pass | pass | 38.329 | 171.24 | 0.224 |
| Physiological KronLSTM, real people | Planned 6 U | pass | pass | | −63.380 | −141.92 | 0.447 |
| Physiological Timestral, real people | Announced 60 g | pass | pass | | 52.992 | 250.10 | 0.212 |
| Physiological Timestral, real people | Logged at the origin | pass | pass | | 22.602 | 252.33 | 0.090 |
| Physiological Timestral, real people | Logged 30 min earlier | fail | pass | | 9.059 | 260.58 | 0.035 |
| Physiological Timestral, real people | 6 U at the origin | fail | pass | | −17.811 | −149.83 | 0.119 |
| Physiological Timestral, real people | 6 U, 30 min earlier | fail | pass | | −11.663 | −192.99 | 0.060 |
| Physiological Timestral, real people | Announced 1 h ahead | pass | pass | pass | 40.028 | 171.24 | 0.234 |

### Livia's pump test days, exact

| Model | Route | Sign | Dose | Quiet before it | Change, mg/dL | Teacher, mg/dL | Share |
|---|---|---|---|---|---:|---:|---:|
| Physiological pretrain, simulated | Announced 60 g | pass | pass | | 36.838 | 250.10 | 0.147 |
| Physiological pretrain, simulated | Logged at the origin | fail | pass | | 4.862 | 252.33 | 0.019 |
| Physiological pretrain, simulated | Logged 30 min earlier | pass | pass | | 11.826 | 260.58 | 0.045 |
| Physiological pretrain, simulated | 6 U at the origin | pass | pass | | −22.589 | −149.83 | 0.151 |
| Physiological pretrain, simulated | 6 U, 30 min earlier | pass | pass | | −39.650 | −192.99 | 0.205 |
| Physiological pretrain, simulated | Announced 1 h ahead | pass | pass | pass | 39.287 | 171.24 | 0.229 |
| Physiological pretrain, simulated | Planned 6 U | pass | pass | | −59.212 | −141.92 | 0.417 |
| Fine-tune after that pretrain | Announced 60 g | pass | pass | | 67.161 | 250.10 | 0.269 |
| Fine-tune after that pretrain | Logged at the origin | fail | fail | | 11.211 | 252.33 | 0.044 |
| Fine-tune after that pretrain | Logged 30 min earlier | pass | pass | | 21.257 | 260.58 | 0.082 |
| Fine-tune after that pretrain | 6 U at the origin | pass | pass | | −24.327 | −149.83 | 0.162 |
| Fine-tune after that pretrain | 6 U, 30 min earlier | pass | pass | | −17.500 | −192.99 | 0.091 |
| Fine-tune after that pretrain | Announced 1 h ahead | pass | pass | pass | 48.157 | 171.24 | 0.281 |
| Fine-tune after that pretrain | Planned 6 U | pass | pass | | −70.252 | −141.92 | 0.495 |
| Usual pretrain, simulated | Announced 60 g | pass | pass | | 22.216 | 250.10 | 0.089 |
| Usual pretrain, simulated | Logged at the origin | pass | pass | | 38.386 | 252.33 | 0.152 |
| Usual pretrain, simulated | Logged 30 min earlier | pass | pass | | 91.534 | 260.58 | 0.351 |
| Usual pretrain, simulated | 6 U at the origin | fail | fail | | 0.892 | −149.83 | −0.006 |
| Usual pretrain, simulated | 6 U, 30 min earlier | fail | pass | | −23.111 | −192.99 | 0.120 |
| Usual pretrain, simulated | Announced 1 h ahead | pass | pass | fail | 35.478 | 171.24 | 0.207 |
| Fine-tune after that usual pretrain | Announced 60 g | pass | pass | | 42.171 | 250.10 | 0.169 |
| Fine-tune after that usual pretrain | Logged at the origin | fail | fail | | 9.794 | 252.33 | 0.039 |
| Fine-tune after that usual pretrain | Logged 30 min earlier | pass | fail | | 13.214 | 260.58 | 0.051 |
| Fine-tune after that usual pretrain | 6 U at the origin | pass | pass | | −30.774 | −149.83 | 0.205 |
| Fine-tune after that usual pretrain | 6 U, 30 min earlier | pass | pass | | −23.390 | −192.99 | 0.121 |
| Fine-tune after that usual pretrain | Announced 1 h ahead | pass | pass | pass | 36.645 | 171.24 | 0.214 |
| Fine-tune after that usual pretrain | Planned 6 U | pass | pass | | −77.587 | −141.92 | 0.547 |
| Physiological KronLSTM, real people | Announced 60 g | pass | pass | | 44.249 | 250.10 | 0.177 |
| Physiological KronLSTM, real people | Logged at the origin | fail | fail | | 10.018 | 252.33 | 0.040 |
| Physiological KronLSTM, real people | Logged 30 min earlier | fail | pass | | 10.807 | 260.58 | 0.041 |
| Physiological KronLSTM, real people | 6 U at the origin | pass | pass | | −25.682 | −149.83 | 0.171 |
| Physiological KronLSTM, real people | 6 U, 30 min earlier | fail | pass | | −16.865 | −192.99 | 0.087 |
| Physiological KronLSTM, real people | Announced 1 h ahead | pass | pass | pass | 35.094 | 171.24 | 0.205 |
| Physiological KronLSTM, real people | Planned 6 U | pass | pass | | −65.642 | −141.92 | 0.463 |
| Physiological Timestral, real people | Announced 60 g | pass | pass | | 48.915 | 250.10 | 0.196 |
| Physiological Timestral, real people | Logged at the origin | pass | pass | | 18.392 | 252.33 | 0.073 |
| Physiological Timestral, real people | Logged 30 min earlier | pass | pass | | 9.812 | 260.58 | 0.038 |
| Physiological Timestral, real people | 6 U at the origin | pass | pass | | −35.394 | −149.83 | 0.236 |
| Physiological Timestral, real people | 6 U, 30 min earlier | fail | pass | | −21.271 | −192.99 | 0.110 |
| Physiological Timestral, real people | Announced 1 h ahead | pass | pass | pass | 37.713 | 171.24 | 0.220 |

## Where the readings are

The usual simulated pretrain is R.124, and the physiological simulated pretrain is R.125. The physiological KronLSTM with no simulated pretrain is R.80, battery label R.80f. The physiological Timestral is R.81, battery label R.81f. Verdict files:

- `docs/metabonet/results/checks/physio_battery/R.124/R124_pretrain/VERDICT.md`
- `docs/metabonet/results/checks/physio_battery/R.124/R124_finetune/VERDICT.md`
- `docs/metabonet/results/checks/physio_battery/R.125/R125_pretrain/VERDICT.md`
- `docs/metabonet/results/checks/physio_battery/R.125/R125_finetune/VERDICT.md`
- `docs/metabonet/results/checks/physio_battery/R.80f/VERDICT.md`
- `docs/metabonet/results/checks/physio_battery/R.81f/VERDICT.md`

Full corrected iLet for the four simulated checkpoints is under `docs/metabonet/results/checks/R.124/` and `docs/metabonet/results/checks/R.125/`. The trainer is `scripts/kronlstm_physio_sim_pretrain.sh`.
