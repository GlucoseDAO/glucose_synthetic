# Physiological response: making the forecasters answer a meal or a dose

## The short answer

Our best forecasters, the KronLSTM line (R.59e, R.66) and the fine-tuned Timestrals (R.52e, R.53e, R.55c,
R.56c), predict glucose well and answer a change of treatment badly. The intervention probe R.79 added one
synthetic meal or bolus to every origin of full corrected iLet and of Livia's test days. Every model lowers
its forecast for a bolus, but by about a fifth of what the textbook insulin curve says. No model except
R.62b, a two-epoch check run, raises its forecast for a meal. A 60 g meal announced to R.66 lowers its
two-hour forecast by 11 mg/dL, where an unbolused 60 g meal raises glucose by about 250 mg/dL. A larger meal
barely moves any of them more than a smaller one. On real clean spans from people's own records (C87), the
models forecast a correction's fall correctly but credit only a third to two thirds of it to the dose, and they
underpredict real meals two- to tenfold.

The cause is mostly in the data, and it is a known failure of this kind of model. In our records a meal
nearly always comes with a bolus, often logged after glucose has started to rise. A closed-loop pump
computes insulin from glucose. A fifth of the corpus logs no carbs at all. A model trained only to fit
observed glucose learns "a logged meal means insulin is coming and glucose will fall". It also learns meals
from the shape of the glucose curve rather than from the carbs channel. Emerson et al. (2023) found the same
negative meal effect in a deep model trained on closed-loop data, at the same 50 to 95 minutes.

Anton chose the use on 2026-10-24: what-if for meals and doses, where a person adds a meal or an insulin dose
they plan and the forecast shows the result. Up to 1 MARD of forecast accuracy may be given up for a model
that answers correctly. The mechanism is C86, an intervention-consistency loss: a share of the training
origins is forecast twice, as served and with one meal or planned dose added, and the difference is held to
physiology's rules. Where that loss stands is this:

- **An announced meal and a planned dose now get physiological answers.** R.80 (the 10-hour KronLSTM R.66
  with a new channel for a planned bolus) and R.81 (the Timestral R.52e) pass their rules: an announced 60 g
  meal raises the two-hour forecast by about 45 to 53 mg/dL, where their parents answered with nothing or a
  fall, and a meal announced an hour ahead changes nothing before it. They cost about 0.4 MARD with announced
  carbs and almost nothing strict on full corrected iLet, and about 0.3 on the board's test set (R.91 to R.93).
- **The insulin type reaches the planned dose only when the model can see it.** R.87 reads each person's own
  inputs and holds the planned dose to a quarter of the textbook curve. Its planned dose acts sooner for
  faster aspart, by group and when the same people are switched, and it is the model to use for a planned
  dose. Its accuracy matches R.80 on iLet, but it is about 0.45 worse on Livia's days.
- **A meal logged in the history is the open problem.** R.86 trained that route and became the first model
  to pass every check, but it cost 1.1 MARD with announced carbs, past the allowance.
- **The models know the person only through a planned dose** (R.88), and reading measured sensitivities in
  the teacher did not help (R.85).
- **Blending the two families wins back the accuracy and keeps the answers.** An equal blend of a physiological
  KronLSTM with the physiological Timestral (R.90) is 0.23 to 0.34 MARD better than either on full corrected
  iLet and passes the same meal and planned-dose checks. Whether a learned gate beats equal shares is R.99.
- **A year of simulated people teaches the announced meal, and the ordinary forecast loss is enough to do it.**
  A streamed 10-hour KronLSTM pretrained on those people with the usual forecast loss, then fine-tuned with
  the physiological loss, passes an announced 60 g meal on full corrected iLet at +43 mg/dL. The same
  fine-tune after a physiological pretrain also passes, at +72 mg/dL. The rule written beforehand asked the
  physiological pretrain to pass where the usual one failed, and both pass, so that loss during pretraining
  is not required. It costs accuracy as well: 18.59 strict and 19.31 with announced carbohydrates, against
  18.48 and 18.58 from the usual pretrain and 18.43 and 18.45 for the physiological KronLSTM trained only
  on real people. The tables are in
  [Synthetic pretraining and the physiological tests](SYNTHETIC_PHYSIOLOGICAL_PRETRAIN.md).

The arms are described in "The arms" below, and the next steps in "What comes next".

## What a model must do: the contract

A what-if forecast answers "what happens if I eat this, or take this dose, and nothing else changes". This
is the open-loop answer; a closed-loop pump's response to the added meal is not simulated (see strategy 8).
The model has two routes, held to different rules for a reason.

- **An announced meal** goes into the carbs channel of the forecast block. Real data fills this channel, and
  in real data a meal is followed by insulin the model never sees. The size the model learns for a meal is
  therefore the size under the person's usual dosing, not the size of an unbolused meal, and forcing the
  unbolused size onto it would contradict every real meal in training. Only rules that hold under any
  dosing are imposed on it:
  - an added meal changes nothing before it happens (causality);
  - it never lowers the forecast (sign);
  - it raises the forecast by at least a tenth of the open-loop rise from 30 to 120 minutes after it. Even a
    meal bolused on time peaks about 70 minutes later (Daenen et al. 2010).

  So the answer of this route reads "if I eat this and do what I usually do".
- **A planned dose** goes into a plan channel that no real data ever fills. In this corpus a future dose is
  mostly computed from the future glucose, so a model shown real future insulin would learn insulin as a
  read-out of glucose. The training code enforces the separation for real data: the windows, the stream plan
  and every scorer fill only the announced channels. The channel is learned only from synthetic doses, held
  to the open-loop curve within a factor of two either way. So the answer of this route reads "and I also
  take this extra dose".
- **A meal or dose logged in the history** at the origin or 30 minutes before it (the history route, R.86) is
  filled by real data too, and a logged bolus's observed effect carries a closed-loop pump's answer to it. It
  gets the dosing-proof rules only: a meal never lowers the forecast and clears the floor, and a bolus never
  raises it. The trainer adds the event by reading the last seven history steps again from the memory it
  stored seven steps before the origin. R.84 found this route the one R.80 left unanswered: a 60 g meal logged
  at the origin moved R.80's forecast by +9 mg/dL at two hours.

The open-loop curve, the teacher, is `metabonet.physio_teacher`:

| Part of the teacher | What it uses |
|---|---|
| Insulin action | Loop's exponential curve: ten minutes of delay, then peak action at 75 minutes for a rapid analogue (55 for faster aspart or ultra-rapid lispro), six hours in all. With `physio_insulin_speed` (R.85) each person's own bolus insulin chooses the curve; otherwise everyone gets the rapid one |
| Carbohydrate absorption | Cescon's curve as Tidepool writes it: nothing for 20 minutes, then a three-hour absorption |
| Sensitivity, in this order | (1) With `physio_people` (R.85): the person's own median over their clean corrections in the training file, where they have at least five (C87). (2) 1544 over the total daily dose of the three days before the origin: the 1800 rule rescaled to the 92 measured people's median. (3) 37.5 mg/dL per unit, their median, where the dose cannot be read, as for injection users under C67 or anyone in AI-READI. R.80 trained with the earlier settings: the 1800 rule and a population figure of 50 |
| Carbohydrate sensitivity | 4.44 mg/dL per gram for everyone (King 2007 measured that ratio of correction factor to carb ratio); C87 found 3.9 for the median person |

The rules of thumb scatter by about a factor of two between people. That is why the loss uses a band
rather than the curve itself.

## What R.79 measured

The table reads each model on full corrected iLet (3,173 origins). It shows the mean change at 120 minutes
for 60 g, and for the 6 U bolus that a 10 g-per-unit ratio gives it. The "share" columns divide that change
by the open-loop teacher's for the population settings, so 1 is the textbook size. The verdict column counts
the pass-or-fail checks of `scripts/physio_verdict.py`: sign and dose growth for five routes, plus whether a
meal with its bolus moves less than the meal alone. The full table, Livia's days included, is in
`docs/metabonet/results/checks/intervention_probe/VERDICT.md`.

| Model | 60 g announced, mg/dL | Share | 60 g logged at the origin, mg/dL | 6 U bolus at the origin, mg/dL | Share | Checks passed |
|---|---|---|---|---|---|---|
| R.66, KronLSTM 10 h | −10.6 | −0.04 | −2.4 | −25.5 | 0.17 | 4 of 11 |
| R.59e, KronLSTM 2 h | −6.7 | −0.03 | +1.6 | −26.2 | 0.17 | 4 of 11 |
| R.62b, KronLSTM after two epochs | +23.4 | 0.09 | +23.2 | −6.4 | 0.04 | 7 of 11 |
| R.52e, Timestral-28M | +1.0 | 0.00 | +3.5 | −17.2 | 0.12 | 6 of 11 |
| R.53e, Timestral-209M | +5.7 | 0.02 | +11.8 | −25.5 | 0.17 | 6 of 11 |
| R.55c, Timestral-123M | −1.2 | −0.01 | +3.9 | −28.3 | 0.19 | 5 of 11 |
| R.56c, Timestral-5M | −4.0 | −0.02 | +3.4 | −27.8 | 0.19 | 4 of 11 |

Three things follow from it.

1. **The bolus route has the right sign everywhere and about a fifth of the open-loop size.** That is close
   to what a closed-loop pump leaves of a correction after it cuts basal. So the bolus route has learned the
   observed effect under dosing, as expected.
2. **The meal route is the broken one.** The only model that answers a meal is the one that trained two
   epochs. Training longer teaches the confounded pattern: R.62b at epoch 2 raised the forecast, and R.59e
   at epoch 78 lowered it.
3. **Meal plus its bolus is read as the bolus alone.** Every trained model except R.62b moves the forecast
   down for 60 g with 6 U, so it is not combining two effects.

R.79b added the insulin type. Every model lowers its forecast sooner for people on faster aspart than for
people on lispro or aspart, so the speed difference was learned from the histories. R.76 and R.77, which
were given the insulin type as an input, do not read it: swapping it moves their forecasts by under 1 mg/dL.

## What real clean spans showed (C87: R.82 and R.83)

The probe compares a model with a textbook curve. C87 compares it with what people's glucose actually did, on
spans of their own records where one event happened and nothing else did. The answer agrees with R.79 and is
sharper: **the models forecast a correction's fall correctly, but mostly from the high glucose rather than from
the dose, and they underpredict real meals two- to tenfold.**

The table reads the held-out clean spans at two hours, the person's own drift subtracted. "Credited to the
event" is the forecast with the event minus the forecast with it removed.

| Real event, held-out spans | People's glucose, mg/dL | Models' forecast, mg/dL | Credited to the event by the models, mg/dL |
|---|---|---|---|
| A correction bolus, 263 spans | −52 | −48 to −57 | −15 to −35 |
| A meal with its bolus, 567 spans | +29 | +6 to +17 | +12 to +17 |
| A meal with no bolus, 111 spans | +33 | +2 to +12 | +14 to +24 |

The seven models are R.79's (R.59e, R.66, R.62b and the four Timestrals); R.80 is read the same way by R.84.

- **Insulin sensitivity.** Measured on corrections, it is 37 mg/dL per unit for the median person among the 105
  with at least five clean corrections and a readable daily dose (35 after the drift correction). The 1800 rule
  gives 43. For one person the rule is off by a factor of three either way (the measured value is 0.3 to 1.5
  times the rule's, tenth to ninetieth percentile), so a person's own measurement is worth far more than a
  better constant. Carbohydrate sensitivity comes out at 3.9 mg/dL per gram for the median person, against the
  teacher's 4.44.
- **Do the models know each person's sensitivity? Only through a planned dose (R.88).** On the spans the
  models seemed to order people as the measurement does, but there a model and the measurement read the same
  stretch. R.88 gave each of the 30 held-out people with at least three clean corrections the same 2 U dose at
  up to 60 quiet origins of their own (`scripts/person_dose_probe.py`). A dose logged at the origin orders people
  worse than the clinical estimate, 1800 over the daily dose, in every model, at about a fifth of the measured
  size, so the agreement on the spans came from the spans' own glucose and dose. A dose planned at the first
  forecast step, which only R.80 and R.85 take, orders people better than the estimate at three hours (rank
  correlation about 0.74 against 0.52) at 0.8 to 0.9 of the measured size; R.85's measured-sensitivity teacher
  did no better than R.80's rule. With 30 people, leads of 0.1 to 0.2 are suggestive rather than settled. The
  per-model table is in `docs/metabonet/results/checks/person_probe/`.
- **No daily pattern** survives pooling: each hour stays within about 10 per cent of the person's own figure.
  The teacher should read a person's sensitivity, not an hourly one.
- **Clean spans come from open-loop records,** as expected: 0.2 per cent of closed-loop spans were kept,
  against 2.2 per cent for sensor-augmented pumps and 6.6 per cent for injections.
- **A selection effect in the drift baseline.** An event-free stretch needs no bolus or carbs for 4 hours, and
  people dose when glucose rises, so such stretches lean towards steady or falling glucose. The subtracted
  drift leans negative and the corrected sensitivity reads about 6 per cent low. Both versions are in
  `docs/metabonet/results/checks/clean_spans/people.csv` (`isf_strict` raw, `isf_adj_strict` corrected); the
  person-level raw figure is the one to use.

## Why the models learn this

- **Dosing follows meals and glucose, so the observed effect of a meal includes the insulin that followed
  it.** In closed-loop data, insulin is also computed from glucose. Control theory has long known that
  identifying the insulin-to-glucose response from such data is ill-posed without outside variation in the
  doses (Finan et al. 2007; the review by Forssell and Ljung, 1999).
  - Emerson et al. (2023) saw it in OpenAPS data: a net glucose-raising insulin effect, and carbs troughs at
    50 and 95 minutes.
  - Zou et al. (2024) saw it in a mechanistic neural ODE: without their causal loss, it learned that carbs
    lower glucose.
  - Prendin et al. (2023) saw it in an LSTM: it learned that insulin raises glucose.
- **Meals are missing or late.** About 19 per cent of training rows come from people who never log carbs.
  Many others log late; Livia logs and boluses 30 to 45 minutes after glucose starts to rise. A model learns
  more from the glucose rise than from the carbs channel, and a late logged meal is followed by falling
  glucose.
- **The architectures make it worse.**
  - **KronLSTM's announced-meal route.** It enters through the forecast block's own embedding. The covariate
    review in the Livia session found that this embedding learns from about 250 times fewer examples than
    the history's.
  - **KronLSTM's doses.** Each arrives as a one-step spike into a normalised memory that overwrites rather
    than adds, so the model has to learn absorption, and how overlapping doses sum, from the spikes alone.
  - **Timestral's covariate rows.** Each row is standardised by its own running mean and spread, then
    squashed by arcsinh. A 60 g meal therefore means a different number in every window, and nearly
    nothing in a window whose history has no meals. Won (2026) measured the general effect: foundation
    forecasters' covariate interfaces give 0.33 to 0.80 of the true effect of an input change, or ignore its
    timing.
- **Two-sided filling may teach insulin as a read-out of glucose.** In closed-loop records, a large in-gap
  insulin delivery means the hidden glucose was high, and every dual-mode model reads in-gap insulin. This is
  a hypothesis; nobody has measured it here yet.

## Strategies, ranked by what they are expected to buy

Each strategy says what it is, why we expect it to work, what it costs, and what applies to KronLSTM and
what to Timestral. "Built" means the code is on main.

1. **Measure every candidate before it answers a what-if (built).**
   - **What.** R.79's probe, read through `scripts/physio_verdict.py`, plus the per-epoch `physio_*` readings
     that C86 adds to streamed KronLSTM training. The probe also checks that a meal announced an hour ahead
     changes nothing before it, and reads a model's planned-dose route. `scripts/physio_battery.sh` runs every
     check on one frozen copy of a checkpoint, the insulin split and C87's clean spans included, so a run can
     be read mid-training (R.84 on R.80) and at its end (R.80f, R.81f).
   - **Why.** Lee et al. (2024) and Ibrahim et al. (2026) both found that the more accurate model can be the
     worse one inside a dosing decision.
   - **Gate.** No model is used for what-if until its meal and planned-dose routes pass sign, dose growth and
     causality.
   - **The real-data half (C87, being built in the Livia session from Livia's suggestion).** The probe is read
     against a textbook curve. C87 reads it against each person's own record instead:
     - it finds the spans where one clear event happened and nothing else did: a correction bolus with no food
       near it, a meal with its bolus, or a meal with no bolus;
     - each span must have a full, steady sensor record and no sign of untracked food;
     - it measures the person's insulin sensitivity by hour of the day from the correction spans;
     - it compares a model's forecast with and without the event against what the glucose actually did.
   - **What C87 needs to read right.** These follow from how the spans are chosen:
     - **Open-loop records.** A closed-loop pump answers every event with its own basal changes, and the iLet
       doses all insulin itself. So clean spans come almost only from injection, sensor-augmented-pump and
       manual-pump records, Livia's MiniMed record among them.
     - **Rules that read the outcome bias the measurement.** Dropping spans that rebounded raises the
       measured sensitivity; dropping spans that went low lowers it. Each is reported with and without these
       rules.
     - **A baseline drift has to come off.** The steady-before rule assumes glucose would have stayed flat
       without the event. Matched spans with no event at the same hour, from the same person, measure the
       drift (the dawn rise, a basal that does not match need).
     - **Very high starting glucose flattens out sooner than insulin explains.** Above about 190 mg/dL the
       kidneys pass glucose into the urine, so corrections from there overstate sensitivity.
     - **Per-hour numbers need pooling.** One person has few clean corrections at a given hour, so each
       person's hourly figure is shrunk towards their own day-wide figure, with an interval.
   - **What C87 gives C86 in return.** The teacher can read the person's measured sensitivity where they have at
     least five clean corrections, instead of 1800 over the total daily dose, which is off by up to a factor of
     three for one person. An hourly figure adds nothing, because no daily pattern survives pooling.
2. **Intervention-consistency loss (built; R.80 and R.81).**
   - **What.** The model is queried on an origin and on the same origin with one event added. Only the
     difference is penalised, never the level, so the forecast is still fitted to data. Events are added at
     every kind of origin, not only where real meals were logged: Monteiro et al. (2022) showed that a
     constraint holds only where it is evaluated.
   - **Evidence.** Zou et al.'s (2024) ranking loss made intervention rankings correct with stable RMSE.
     Interventional Flow Matching's sign hinge (2026) raised directional consistency in simulation from 0.48
     to 0.94, but cost 5 mg/dL of RMSE at 120 minutes there. The physics-guided lake model (Daw et al. 2017)
     cut inconsistent predictions from 73 per cent to nearly none and improved accuracy as well.
   - **Cost on KronLSTM.** The probed block is decoded again from the memory already computed for the origin,
     so a step costs about a fifth more.
   - **Cost on Timestral.** The probed windows are forecast twice more in full.
   - **Expected.** The meal sign is right on at least 80 per cent of origins. The planned bolus lands in the
     band on at least half of them. The forecast costs well under the 1 MARD allowance; our bet is 0.1 to
     0.3, since the loss constrains only the response.
3. **Physiological input curves per insulin type.**
   - **What.** Feed insulin on board, carbs on board and their glucose-rate curves (`metabonet.physio_channels`
     already computes them), with the insulin curve's peak set by the person's insulin speed.
   - **Evidence.** Prendin et al. (2023) put fixed kernels of this kind in front of an LSTM. The LSTM's learned
     signs turned correct, at a cost of 0.2 to 0.3 mg/dL of RMSE, and a replayed correction-bolus aid raised
     time in range from 61 to 81 per cent. Finan et al. (2007) found that smoothed inputs raised an
     identified model's fit from 14 to 71 per cent of variance.
   - **On our side.** W41 measured these channels for accuracy only, a 0.025 MARD gain, and never for the
     response.
   - **Insulin type.** This is the principled way to use it: it sets the curve's timing, where a generic
     per-person input was ignored by R.76 and R.77.
4. **An additive effect head whose sign is fixed by construction (next to build; a code item still to be numbered).**
   - **What.** The forecast becomes the backbone's forecast plus, for every event, a non-negative kernel times
     the dose times a person's gain. The gain is positive, and is predicted from the encoder or read from the
     total daily dose. The head works in mg/dL, outside any normalisation.
   - **Why it matters for Timestral.** It is the only route by which a planned dose can reach Timestral with
     its size intact, so it is how Timestral gets a planned-dose route.
   - **Evidence.**
     - Rubin-Falcone et al. (2023) used a sign-restricted additive decoder for sparse inputs.
     - Runje and Shankaranarayana (2023) and Wehenkel and Louppe (2019) give monotone heads that hold by
       construction.
     - APHYNITY (Yin et al. 2021) is the general form: a physical model plus a learned remainder.
   - **Risk.** The backbone can cancel the head through its own reading of the events. The guard is to apply
     the consistency loss to the backbone's own event path, so the head carries the effect.
5. **Counterfactual targets from personal digital twins.**
   - **What.** Fit a small physiological model to each training window, for example a ReplayBG-style Bergman
     model or our simglucose parameters. Add an unbolused meal or a changed bolus, and train on the real
     glucose plus the twin's predicted difference.
   - **Why.** This repairs the data rather than the model, and it keeps the real noise.
   - **Evidence.** Hughes et al. (2021) validated residual-preserving replay to under 10 per cent MARD.
     Villa-Tamayo et al. (2024) reproduced a randomised trial's time in range within a point. Prendin et al.
     (2026) used twins to augment a neural forecaster.
   - **Caveat.** No study shows that pretraining on simulated people transfers the response to real data.
     W41's simulated pretraining did not move accuracy, and it never measured the response.
   - **Cost.** Twin fitting is CPU work, done once.
6. **Repair the logs.**
   - **What.**
     - Re-time late meals to their bolus or to the start of the glucose rise (Beauchamp et al. 2021).
     - Infer unlogged meals from glucose, as a separate channel flagged as inferred (Zheng et al. 2019;
       Wang and Fox 2023).
     - Give each person's logging habit as an input: meals logged a day, and the share of boluses that come
       with carbs.
   - **Expected.** This is the strongest lever for partial loggers like Livia. Emerson et al. found that
     relabelling unreported carbs turned the learned meal effect positive.
7. **Learn the dose response from the doses that were not computed from glucose.**
   - **What.** Weight the planned-dose route's real supervision towards injection, sensor-augmented-pump and
     manual-pump records, and towards correction boluses with no meal nearby.
   - **Evidence.** Rubin-Falcone et al. (2024) did it in two stages, with a monotone alignment term. Their
     counterfactual error was 34.0 against 43.6 mg/dL, and the share of real boluses moved the right way was
     0.86 against 0.73.
   - **Gain constraints** of the kind Messori et al. (2016) put on identified models carry over:
     - the summed insulin response is negative;
     - the summed meal response is positive;
     - their ratio is bounded.
8. **Closed-loop what-if, not chosen now.**
   - **What.** G-computation: a policy head predicts the pump's insulin from the forecast, and the outcome
     model reads the predicted insulin. G-Net, the G-Transformer and Hızlı et al. (2023) are the templates.
   - **Status.** Anton chose open-loop what-if on 2026-10-24, so this waits until someone asks what a
     closed-loop pump would do.

Not recommended, with the reason:

- **Adversarial balancing,** as in the Counterfactual Recurrent Network and the Causal Transformer. Huang et
  al. (2024) found it no better than plain training on time series, and unstable under strong confounding.
- **Invariance penalties on the forecast loss** across studies. DomainBed (Gulrajani and Lopez-Paz 2021)
  found no gain over tuned plain training. An across-study variance penalty on the consistency loss is a
  possible later variant.
- **Classifier-free guidance at inference.** It amplifies a response, and it would amplify a wrong sign too,
  so it waits until signs are right.

## The arms

Each is a request row (Anton's ask). R.80 and R.81 warm-start their parents and add one thing, the
consistency loss at weight 0.5 with the meal floor at a tenth; each later arm changes one thing in R.80's
recipe. When training ends, each runs the full battery (`scripts/physio_battery.sh`) on its own selected
checkpoint.

- **R.80: R.66 with a planned-bolus channel and the loss (keep).**
  - **Training.** Streamed whole people as R.66 was, at a learning rate of 2e-4, at most 30 epochs with
    patience 8. Every epoch reports the readings and the probe's consistency value on MetaboNet validation;
    the checkpoint is selected on the forecast loss plus the weighted consistency value.
  - **Result.** It passes both clauses of its rule and is the first model allowed to answer what-if
    questions. At its selected epoch 5, full corrected iLet reads 18.43 strict and 18.45 announced, against
    R.66's 18.36 and 18.02. On iLet (R.84) an announced 60 g meal raises its forecast by 45 mg/dL at two
    hours (R.66: −11), a meal an hour ahead changes nothing before it, and a planned 6 U dose lowers it by
    63. The costs: announced carbs no longer improve the forecast, and a meal logged at the origin still
    barely moves it (+9).
- **R.81: R.52e with the loss on its forecast-mode windows (keep).**
  - **Training.** Timestral-28M in dual mode as R.52e was, two full epochs, selected on validation MARD at
    60 minutes as R.52e was.
  - **Result.** It passes both parts of its rule. An announced 60 g meal now raises its forecast by 53 mg/dL
    at two hours (R.52e: +1), and a meal announced an hour ahead changes nothing before it. At its selected
    epoch 2, full corrected iLet reads 18.20 strict, 18.56 announced and 7.56 two-sided, against R.52e's
    18.22, 18.06 and 7.63, so announcing a meal no longer improves its forecast. A bolus logged at the origin
    still fails the direction check on iLet, and on clean real corrections it credits the insulin with 21.5
    mg/dL per unit against the people's 36, as the KronLSTMs do. Timestral has no planned-dose input.
- **Simulated pretraining, usual and physiological (R.124 control, R.125 no effect).**
  Both start from the yearly simulated parquet, stop on each simulated person's own tail, and then
  fine-tune with R.80's loss on the three real sources. R.124's pretrain is the usual forecast loss and
  has no plan channel. R.125's pretrain already uses the consistency loss and the plan channel. The
  registered rule keeps the physiological pretrain only when its fine-tune passes the announced meal on
  full corrected iLet and R.124's fine-tune does not. Both fine-tunes pass, at +42.9 and +71.8 mg/dL, so
  the physiological pretrain is not required, and R.125's fine-tune is the less accurate of the two.
  The readings, the training settings and both pairs are in
  [Synthetic pretraining and the physiological tests](SYNTHETIC_PHYSIOLOGICAL_PRETRAIN.md).
- **R.85: R.80 with a teacher that reads each person (no effect).** R.80's recipe exactly, except the teacher:
  measured sensitivity where C87 has five clean corrections, the rescaled rule elsewhere, and each person's
  insulin speed for the curve. It came out the same as R.80 on every reading (18.43 strict and 18.46 announced
  at its selected epoch 5; planned 6 U −61 at two hours), and by its own rule the insulin speed did not reach
  the planned dose: faster-aspart users' dose had reached only 0.014 more of its 4-hour fall by 60 minutes than
  rapid users' (0.04 was required). Three reasons: measured sensitivities reached only 70 of 3,618 training
  records; the model already answered inside the factor-of-two band around both teachers, so the loss had
  nothing to push; and the model cannot see anyone's insulin type.
- **R.87: R.85 with insulin speed as an input and a band of a quarter (keep).** The version-2 per-person
  inputs, so the model sees each person's insulin speed, and the planned dose held within a quarter of the
  teacher's curve or 5 mg/dL. Insulin type had failed each half alone: as an input nothing forced (R.76 to
  R.78) and as a teacher the model could not read (R.85). Together they work, and all three parts of its rule
  hold. By 60 minutes a planned 6 U dose has done 0.49 of its 4-hour fall for faster-aspart users and 0.38 for
  rapid users, a gap of 0.11 against the 0.04 required (R.85: 0.01; the teacher's own gap is 0.07), and
  serving the same people as ultra-rapid and then as rapid users moves it by 0.06 against 0.03. At its selected
  epoch 13, full corrected iLet reads 18.42 strict and 18.43 announced, level with R.85, and its planned dose
  is larger, 0.55 of the textbook fall at two hours against R.85's 0.43. Each person's own inputs with the
  tight band are now the default for the planned dose. Outside its rule: a logged meal still barely moves the
  forecast (+4 mg/dL), and on Livia's days it is about 0.45 worse than R.66, where it reads her own inputs.
  Every trained model front-loads the planned dose compared with the textbook curve: a third to a half of the
  4-hour fall by 60 minutes, against a sixth to a fifth.
- **R.86: R.85 with the history route (worse).** R.85's recipe exactly, plus history probes on a quarter of
  the origins whose history logs carbs or boluses. It is the first model to pass all 16 checks of the verdict
  on both pairs: a 60 g meal logged at the origin now raises its two-hour forecast by 63 mg/dL on full
  corrected iLet, where R.85 gave +9. But it is closed as worse by the third clause of the rule it registered
  before launch, the accuracy allowance: at its selected epoch 4 full corrected iLet reads 19.11 with
  announced carbs, 1.09 above R.66, and 18.96 strict, and the error rose with every epoch. Its spans clause
  failed too: on real meals with their bolus it credits +17 as R.85 did, against the observed +29, and on
  meals eaten alone +44, overshooting the observed +33 about as much as R.85 fell short. Its first three
  epochs were inside the allowance, so a lighter weight or an earlier stop could keep the logged routes at a
  smaller cost; that needs its own arm.
- **R.90: equal blends of a physiological KronLSTM with the physiological Timestral (keep).** R.80 with R.81
  and R.87 with R.81, averaged with equal shares over 30 to 120 minutes and read as one model by the same probe
  and verdict (`scripts/physio_blend.sh`). A blend's change for an event is the mean of its members' changes,
  and a planned dose comes from the KronLSTM alone, because the Timestral cannot read one. Both blends beat
  their better member by 0.23 to 0.34 MARD in both modes on full corrected iLet, and both keep the what-if:
  an announced 60 g meal raises the two-hour forecast by about 49 mg/dL, a planned 6 U dose lowers it by 63
  (R.80 with R.81) or 77 (R.87 with R.81), and a meal with its bolus now moves the forecast less than the meal
  alone, which no single model passed; 14 of 16 checks each. The two families make partly different errors
  even though their strict errors correlate at 0.93 at 60 minutes. The parents' blend, R.66 with R.52e, is the
  reference: it is 0.44 better with announced carbs (17.70) and fails the meal checks, so once blended the
  physiology costs about 0.03 strict and 0.44 with announced carbs, inside the allowance.

What the physiology arms cost in accuracy, on one scorer (R.79's probe), average MARD over 30 to 120 minutes:

| | Full iLet, announced carbs | Full iLet, strict | Livia, announced | Livia, strict | Clean spans: correction, meal with bolus, meal only |
|---|---|---|---|---|---|
| R.66 | 18.12 | 18.40 | 19.33 | 19.44 | 11.08, 16.44, 16.37 |
| R.80 | 18.48 | 18.45 | 19.26 | 19.29 | 10.81, 15.95, 16.46 |
| R.85 | 18.49 | 18.46 | 19.30 | 19.35 | 10.80, 15.97, 16.44 |
| R.86 | 19.19 | 19.03 | 19.67 | 19.62 | 10.85, 16.71, 17.94 |
| R.87 | 18.48 | 18.46 | 19.81 | 19.87 | not read: it needs per-person inputs the spans do not supply |
| R.52e, the Timestral parent | 18.06 | 18.22 | 19.36 | 19.66 | 11.23, 16.44, 17.52 |
| R.81 | 18.56 | 18.20 | 19.59 | 19.66 | 11.22, 16.27, 16.84 |
| R.80 with R.81, equal blend (R.90) | 18.14 | 17.96 | 19.12 | 19.16 | not read: the span check serves single models |
| R.87 with R.81, equal blend (R.90) | 18.14 | 17.97 | 19.32 | 19.38 | not read: the span check serves single models |
| R.66 with R.52e, the parents' blend (R.90) | 17.70 | 17.93 | 19.00 | 19.18 | not read: the span check serves single models |

For R.80 and R.85 the cost sits in one mode: forecasting with announced carbs on iLet, 0.37 worse, because
the meal must now raise glucose while the iLet doses for every announced meal. Strict forecasting moves 0.06.
On Livia's days, clean corrections and clean meals with their bolus they are better, and on clean meals eaten
alone 0.1 worse. R.87 matches them on iLet and is about 0.45 worse on Livia's days. R.86, which also trains
the history route, pays almost everywhere: about 1.1 with announced carbs on iLet, 0.6 strict, and 1.6 on
clean meals eaten alone. R.81 shows the same pattern as R.80 against its own parent: 0.5 worse with announced
carbs, level strict and two-sided.

On the board's test set the cost is the same for both families and about a quarter of a point. R.91, R.92 and
R.93 scored the kept checkpoints the way their parents' training jobs did, reading the carbs the test file
announces, so the rows compare with the announced-carbs cost on iLet and come out smaller than it. The cost grows
with the horizon, from almost nothing at 30 minutes to about 0.55 at 120, and R.87's per-person inputs and tight
band cost nothing beyond R.80's.

| Board's test set, MARD | 30 min | 60 min | 90 min | 120 min | Average | Against the parent |
|---|---|---|---|---|---|---|
| R.66 | 9.32 | 15.36 | 18.85 | 20.97 | 16.13 | |
| R.80 | 9.36 | 15.52 | 19.20 | 21.51 | 16.40 | +0.27 |
| R.87 | 9.36 | 15.54 | 19.23 | 21.54 | 16.42 | +0.29 |
| R.52e | 9.33 | 15.39 | 18.87 | 21.01 | 16.15 | |
| R.81 | 9.37 | 15.54 | 19.22 | 21.57 | 16.43 | +0.28 |

Reading rules, registered before launch:

- **The response passes** when, in the arm's own probe, the announced-meal route passes sign and dose
  growth on full corrected iLet. For R.80 it also needs its last-epoch `physio_pass` to reach 0.8 on
  MetaboNet validation, with the planned 4 U bolus inside the band on at least half of the origins.
- **The accuracy holds** when the average MARD over 30 to 120 minutes on full corrected iLet is no more than
  1.0 above the control in each mode the control reports. This is Anton's allowance; a smaller difference is
  reported in numbers, not rounded to "unchanged".
- **Verdicts.**
  - Both pass: the arm is **keep**, and it is the first model allowed to answer what-if questions.
  - The response passes and the accuracy does not: **promising**, and the weight is halved in a follow-up.
  - The response fails: **worse** for the mechanism on that family, and strategy 4 (the effect head) is
    the next attempt there.

## What comes next, as checkable steps

- **A physiological Timestral-5M for a phone (R.116, then R.117 for Livia; Anton, 28 October).** R.81's recipe
  with only the parent changed, to R.56c, the 5M model (full corrected iLet 18.35 strict and 18.12 announced).
  It is read by R.81's rule against R.56c. Expected: an announced 60 g meal raising the two-hour forecast by
  about 40 to 55 mg/dL, as R.81 did on the 28M, at a cost of about 0.4 MARD with announced carbs and almost
  nothing strict, because R.81 paid that and the loss constrains only the response. R.117 fine-tunes it for
  Livia by R.102's recipe once R.116 ends. A kept R.116 is published as ONNX beside R.81.
- **A learned gate on top of R.90's blends (R.99a to R.99c, armed).** Gradient-boosted trees give every origin,
  horizon and mode its own share of each member, instead of R.90's equal shares.
  - What it reads: the last day of glucose and of logged insulin and meals, the person's delivery family and
    insulin speed, and both members' strict forecasts. It never reads an announced meal or a planned dose, so an
    origin's share is fixed before any what-if is added and the blend's answer stays a mix of its members'.
  - What it learns from: both members' forecasts on MetaboNet `tune_new` people, whom neither trained on (R.99b
    builds that pair in the corrected-iLet layout). Five person-disjoint folds and a shuffled-label control
    check it there; the frozen gate is then applied once to full corrected iLet and Livia's days.
  - Release: R.99a measures, with the answers in hand, how much any per-origin share could gain over the equal
    blend. The gate runs only if a coarse version (one share per fifth of the members' disagreement) gains at
    least 0.10 on full corrected iLet.
  - Expected: 0.00 to 0.05 below the equal blend, because the members' strict errors correlate at 0.93 and the
    same kind of gate gained 0.007 over an equal pair of five older forecasters (W28.2). It is kept only at 0.03
    below the equal blend in both modes with the same physiological checks passed.
- **Fine-tune the physiological models for Livia**, filed as R.101 (R.80) and R.102 (R.81) on 27 October:
  both her records, R.76's data and per-person inputs, the consistency loss kept on, and for the KronLSTM a
  teacher that reads her pre-pump sensitivity (46.2 mg/dL per U, measured) and her pump record's dose rule.
  R.80 rather than R.87, because R.80 is the most accurate physiological model on her days (19.29 strict,
  against R.87's 19.87). Expected: her pump-day accuracy level with R.66 untrained, every route R.80 and R.81
  pass still passing, and the planned-dose response closer to her own numbers. The plan's section for R.101
  and R.102 has the details.
- **The history route at a smaller cost.** R.87's recipe plus R.86's history route at a lighter weight or a
  smaller share, or the same run stopped at epoch 2 or 3, which were inside the allowance. Read against R.87.
  Expected: a logged 60 g meal raising the two-hour forecast by at least 20 mg/dL with full corrected iLet
  within 1.0 of R.66 with announced carbs, because R.86's cost grew with training from inside the allowance.
- **Build the additive effect head:** first for Timestral's planned dose, then as an alternative to the
  plan channel on KronLSTM. Read it against R.81 and R.80 with the same probe. Expected: a planned-dose sign
  that is correct by construction, with the band met on at least 80 per cent of origins, because the gain is
  read from the person's own insulin.
- **Add the insulin- and carbs-on-board channels** (strategy 3) to the KronLSTM history, with the insulin
  speed setting the curve. Read it with R.79b's split by insulin type. Expected: faster-aspart people's bolus
  response peaks earlier than in R.66, because the curve says so rather than the history.
- **Measure the two-sided hypothesis.** Probe R.59e's two-sided mode with in-gap insulin raised and lowered.
  A forecast that rises with in-gap insulin confirms that filling teaches insulin as a read-out of glucose.

## Supplement

### Pass bands

These come from the pharmacology review of 2026-10-24, for an adult with ISF 30 to 80 mg/dL per unit and a
carb ratio of 8 to 15 g per unit.

| Event | Sign | Timing | Size |
|---|---|---|---|
| 60 g mixed meal, no bolus | Rises from about 15 minutes on and keeps rising | 6 to 25 per cent absorbed by 30 minutes, 30 to 69 by 60, 78 to 95 by 120; a plateau at 2.5 to 4 hours | 60 × ISF / CR, about 260 to 310 mg/dL for consistent settings; flattened above the kidney threshold (about 190 mg/dL) and at the sensor ceiling |
| 2 U and 5 U rapid analogue, no meal | Falls until the nadir | 3 to 6 per cent of the effect by 30 minutes, 17 to 25 by 60, 50 to 64 by 120; nadir at 3.5 to 6 hours | Dose × ISF: 60 to 160 mg/dL for 2 U, 150 to 400 for 5 U; the 5 U effect about 2.5 times the 2 U one |
| The same under a closed-loop pump | Same sign | A meal peaks at 60 to 120 minutes and comes back down | Roughly 40 to 70 per cent of the open-loop size for a meal (Tornese et al. 2022; one study) |

### Sources

The literature reviews were run on 2026-10-24 by four research agents. Each citation was confirmed on its
primary page; preprints are marked.

| Source | Where | What we use from it |
|---|---|---|
| Emerson, McConville and Guy 2023 (preprint) | arxiv.org/abs/2310.14743 | Our symptom on closed-loop data |
| Zou et al., Hybrid² Neural ODE Causal Modeling, ICML 2024 | arxiv.org/abs/2402.17233 | Counterfactual ranking loss |
| Dolatpour Fathkouhi et al., Interventional Flow Matching, 2026 (preprint) | arxiv.org/abs/2606.29386 | Signed sensitivity hinge and its cost |
| Monteiro et al., UAI 2022 | arxiv.org/abs/2205.08247 | Constrain at off-data points |
| Gupta et al. 2019 | arxiv.org/abs/1909.10662 | Point-wise monotonicity penalty |
| Daw et al., physics-guided lake model 2017 | arxiv.org/abs/1710.11431 | Hinge on unlabelled points |
| Prendin et al., Sci Rep 2023 | doi 10.1038/s41598-023-44155-x | Kernels in front of an LSTM fix the signs |
| Rubin-Falcone et al., AAAI 2023 | arxiv.org/abs/2304.08593 | Sign-restricted sparse-input decoder |
| Rubin-Falcone et al., Comput Biol Med 2024 | doi 10.1016/j.compbiomed.2024.108995 | Two-stage exogenous-bolus training |
| Miller, Foti and Fox, MLHC 2020 | proceedings.mlr.press/v126/miller20a.html | Hybrid UVA/Padova model; LSTM blind to a bolus |
| Lee et al., IEEE TBME 2024 | doi 10.1109/TBME.2024.3424665 | Accuracy against control quality |
| Ibrahim et al., Front Endocrinol 2026 | doi 10.3389/fendo.2026.1958918 | Graded perturbation audit as a release gate |
| Won 2026 (preprint) | arxiv.org/abs/2610.08118 | Covariate attenuation in foundation forecasters |
| Huang et al., ICML 2024 | arxiv.org/abs/2408.08815 | Balancing does not help |
| Runje and Shankaranarayana, ICML 2023 | proceedings.mlr.press/v202/runje23a.html | Monotone layers by construction |
| Wehenkel and Louppe, NeurIPS 2019 | arxiv.org/abs/1908.05164 | Positive-integrand dose response |
| Yin et al., APHYNITY, ICLR 2021 | arxiv.org/abs/2010.04456 | Physical model plus learned remainder |
| Cappon et al., ReplayBG, IEEE TBME 2023 | doi 10.1109/TBME.2023.3286856 | Personal replay twins |
| Hughes et al., J Diabetes Sci Technol 2021 | doi 10.1177/1932296820973193 | Residual-preserving replay |
| Villa-Tamayo et al., Diabetes Technol Ther 2024 | doi 10.1089/dia.2023.0595 | Replay reproduces a trial |
| Prendin et al., IEEE TBME 2026 | doi 10.1109/TBME.2025.3635264 | Twin augmentation of a neural forecaster |
| Beauchamp et al., Sensors 2021 | doi 10.3390/s21093303 | Re-timing late meals |
| Zheng et al., JAMIA 2019 | doi 10.1093/jamia/ocz159 | Unlogged meal detection by simulation |
| Wang and Fox, ML4H 2023 | proceedings.mlr.press/v225/wang23a.html | Latent meals in a mechanistic VAE |
| Finan et al., Diabetes Technol Ther 2007 | doi 10.1089/dia.2007.0202 | Collinear meals and boluses defeat identification |
| Messori et al., Comput Methods Programs Biomed 2016 | doi 10.1016/j.cmpb.2016.06.006 | Gain-sign constraints |
| Hızlı et al., ICML 2023 | proceedings.mlr.press/v202/hizli23a.html | Policy and outcome modelled apart |
| King and Armstrong, J Diabetes Sci Technol 2007 | doi 10.1177/193229680700100107 | Correction factor = 4.44 × carb ratio |
| Daenen et al., Diabetes Metab 2010 | doi 10.1016/j.diabet.2009.12.002 | Bolused meal peaks at about 72 minutes |
| LoopKit exponential insulin model | github.com/LoopKit/LoopKit | Insulin action curve and its presets |
| Tidepool data-science models | github.com/tidepool-org/data-science-models | Cescon carbohydrate curve |
