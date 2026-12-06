# The GPU simulator: simulated type 1 people for counterfactual pretraining

![Graphical abstract: bodies, behaviour, GPU simulation, outputs, checks against real records, pretraining](gpu_simulator_abstract.svg)

We pretrain glucose forecasters on simulated people with type 1 diabetes and then carry them to real records. A
simulator gives two things real data cannot: every input the body received, on time and unlogged as well as logged,
and the outcome of a different decision at the same moment (a counterfactual branch). A model that learns from
those branches can learn what a bolus or a meal does, not only what usually follows it.

The simulated people have to live like real ones. Real people dose late, forget, miscount carbohydrate, stack
corrections, over-treat lows, sleep through alarms and fall ill. They go low and high from time to time and correct
with food or insulin. The simulator does all of that, on the GPU. Its population is checked against MetaboNet's
people and Livia's own records, by how each person delivers insulin.

## How it works

1. **Bodies.** UVA/Padova patient templates from simglucose: adults, adolescents and children, each jittered into a
   new person. On top of them come the generator's body drifts: a dawn rise in the liver's glucose output, exercise
   and its after-effect, absorption that changes with each infusion site, an insulin need that varies from day to
   day, a menstrual cycle, and illness. A cold lasts about a week and comes about three times a year.
2. **Life and behaviour** (`synthetic.gpu.life`). Each person is on a closed loop (35 %), a pump without automation
   (25 %) or injections (40 %), and has their own habits: a bedtime, how often they check, how far off their settings
   are, how hard they dose, how they treat a low. Each day is planned from those habits.
3. **Run on the GPU** (`synthetic.gpu.patient`, `synthetic.gpu.generator_behaviour`). Every minute the person looks at their sensor or does
   not, doses, eats or sleeps, the loop acts, and the body's thirteen equations move on. One 11 GB card runs about
   3,000 person-days a second.
4. **What each person gives.** Sensor glucose and true glucose, insulin as delivered, carbohydrate eaten and
   carbohydrate logged, and counterfactual branches with their outcomes.
5. **Checked against real records** (`synthetic.gpu.check`, `synthetic.gpu.calibrate`). Each delivery group is compared with
   MetaboNet's medians and spreads for the same group. The checks are time below 70 and 54, time above 250, lows and
   highs a week, lows that rebound high, and mean glucose. Time outside 40 to 400 is read against how often Livia's
   own sensor sat at its floor and its ceiling. The behaviour settings are calibrated on a grid against these
   targets.
6. **Pretraining** (in the downstream forecasting repository). Models forecast from the past and the decision being made
   now, and never see future insulin, meals or glucose.
7. **Real people** (in the downstream forecasting repository). The pretrained models are scored zero-shot on corrected iLet and
   MetaboNet's validation people, then fine-tuned, against a random start and against Timestral.

Stage 2, not built yet, adds reporting bias on top of the clean data. Most carbohydrate is never logged, carbs are
logged only alongside a bolus, entries come late and the sensor has gaps. A multitask model recovers the missed carbs
while it forecasts, with the simulator's true carbs as its loss.

## Settings

Every setting lives in one YAML file, [`src/synthetic/gpu/simulation.yaml`](../../src/synthetic/gpu/simulation.yaml),
with a comment on each value. Its `generator` section sets the generator's loop and body drifts, and its `behaviour`
section sets the people. `Life.load()` reads it; the code holds no values of its own. This section says in words what
the file holds; when the file changes, this section changes in the same commit. A range is drawn uniformly once per
person unless it says per event.

**Who is who.** 35 % of people are on a closed loop, 40 % inject (multiple daily injections) and 25 % wear a pump
without automation. The loop aims at 120 to 160 mg/dL and may give at most 1.5 times the person's basal. Children,
adolescents and adults are 15, 20 and 65 % of templates, and portions scale with body weight to the power 0.75.

**Meals and dosing.** Each person eats 70 to 100 % of the planned meals (grid 7 of 5 December, see
[ADDITIONS.md](ADDITIONS.md); 75 to 110 % before), plans each meal bolus from 20 minutes before to 10 minutes after
the meal, with meal size varying 30 % from day to day,
misses 10 to 40 % of meal boluses and miscounts carbohydrate by 20 to 60 %. They dose every bolus and correction 1.0
to 1.6 times what their settings say, because people dose to come down rather than to sit high. This is the setting
of calibration grid 6 (`synthetic.gpu.calibrate`, 3 December), the one that matched MetaboNet's medians by mode on both
sides: time below 70 at 2.2, 2.9 and 3.2 % on a loop, a pump and injections, against 2.3, 3.3 and 3.8 %; above 250
at 4.8, 6.5 and 9.5 %, against 5.5, 8.3 and 9.5 %; and the sensor at 40 or 400 at Livia's own rates on a loop and a
pump (0.06 and 0.13 %, 0.12 and 0.12 %, against her 0.07 and 0.12 %), about twice them on injections. Smaller meals
left the highs at half the real rate, and larger, more varied ones made the extremes three to five times too
common. Grid 7 (5 December), scored on the whole-population realism gate against MetaboNet's fit people, then made
the meals smaller, the meal boluses earlier, the rescues smaller and lows noticed sooner: with the rescue gut on,
it passes the gate on two seeds where grid 6 did not (the rise after a meal had been 64 mg/dL against a real
90th percentile of 63). Their carb ratio and correction factor carry a 20 % error against what their body
needs. Off a loop they correct towards 90 to 130 mg/dL; on a loop towards the loop's target.

**Mistakes everybody makes.** Up to 20 % of meal boluses are 15 to 60 minutes late. People check 8 to 20 times a day
on a loop, 6 to 16 on a pump and 3 to 10 on injections, and correct only when they look; above 250 they correct 85 %
of the time, above 300 always, and corrections come at least 90 minutes apart (120 on injections) unless glucose is
over 300 and not falling. They ignore part of the insulin still acting when they correct: up to 20 % on a loop, 30 %
on a pump, 20 to 60 % on injections, and all of it above 350. Corrections in the two hours before bed are halved.

**Lows.** An awake person notices a reading between 55 and 70 with a chance of 30 to 80 % in each 5-minute step, and
always below 55. They eat 0.15 to 0.35 g of carbohydrate per kilogram (8 to 35 g), times 0.7 to 1.2 on each occasion,
which is where the rebounds come from. They take more only once glucose stops rising, and not in the 20 minutes after
eating 20 g or more.

**Injections.** The long-acting dose is taken at 19 to 23 h, split morning and evening by a quarter of people,
titrated with a 15 % error, absorbed with a 20 % day-to-day variation, forgotten on 1 to 6 % of days and 1 to 5 hours
late on 5 to 25 %. Pens dose in half or whole units. Meal shots come 30 minutes before to 15 minutes after eating and
are missed 3 to 15 % more often than on a pump.

**Pumps and loops.** An infusion site fails 0.01 to 0.06 times a day, delivering 20 to 60 % of its insulin for 4 to
24 hours, until the person changes it or a reading above 300 makes them. The loop is off 0.02 to 0.08 times a day for
2 to 12 hours, and the sensor warms up for 2 hours every 10 days.

**Sleep.** Bedtime is 21:30 to 01:00, give or take 45 minutes a night, for 6.5 to 8.5 hours. Nobody eats or doses
asleep. A low alarm wakes a person 50 to 90 % of the time on a loop, 40 to 85 % on a pump and 20 to 70 % on injections;
a high above 300 wakes them 5 to 30 % of the time, and above 350 half the time.

**Body drift.** Glucose output from the liver rises and falls 10 % over the day. Exercise comes 2 to 4 times a week.
The infusion site's absorption varies 20 % from one site to the next. The insulin need varies from day to day (target
by 8 mg/dL, basal by 10 %), and people modelled as cycling get a 28-day cycle.

**Additions beyond the original model, switched by setting.** Each is measured in
[ADDITIONS.md](ADDITIONS.md). `insulin_types` gives each person a rapid-acting insulin and an absorption delay
(`synthetic.gpu.insulin`): Fiasp for 15 % of loop users, regular human insulin for 4 % of pump users and 7.5 % of
people who inject, ultra-rapid lispro for nobody, and the standard analogue for everyone else, the shares MetaboNet
records by delivery mode. `rescue_gut` sends the carbohydrate eaten for a low through a fast gut of its own (the
glucose-drink fit of Dalla Man 2006, emptying thresholds fixed in grams) instead of the meal's. After the
recalibration of 5 December the rescue gut is on by default and insulin types are off. `insulin_action` scales each
person's insulin sensitivity (Vmx, kp3) and speed of action (p2u, ki), with meal doses following the body; it is off,
because in correction windows with no carbohydrate eaten the bodies already match MetaboNet. The meal-composition settings
(`meal_composition`, `meal_fat_resistance`, `meal_protein_glucose`, `diet_types`, `meal_speed_log_sd`;
`synthetic.gpu.meals`) give each meal fat and protein and each person a diet; all are off, and the counterfactual
population refuses them until its branch replays carry the meal arrays. With all three off the
simulator is the original model.

**Illness, as it stands and as it changes next.** An illness is an occasion lasting 5 to 9 days, about 3 a year,
which is about 20 sick days a year (most colds last a week; people report only the severe part).
Until 3 December the calibration used the generator's code test setting of 6 a month, which put people sick on most
days and drove a few bodies past 1,000 mg/dL. Today an illness raises the liver's glucose output by 12 % and lowers
insulin-driven uptake by 12 % for its whole length, and raises the loop's target by 15 mg/dL. The next change replaces
that flat effect:

- each episode follows a curve, a mild start, a peak of 2 to 3 days and a mild tail, with its peak strength drawn per
  episode, so most colds raise the insulin need by 10 to 20 % and a fever by 25 to 50 %;
- about one episode in four is a stomach illness, with less food eaten and kept down and a slightly lower insulin
  need, which is the side that gives lows;
- people respond as sick-day guidance teaches: more checks, larger corrections or a raised basal, and less food, most
  of all at the peak, and they keep raised doses a little too long afterwards.

The check for illness is set before the change, against each person's own weeks without illness and from clinical
sick-day guidance rather than measured data, since neither Livia's records nor MetaboNet mark sick days: mean glucose
up about 20 to 40 mg/dL over an episode, time above 250 about doubled, lows unchanged in a cold and higher in a stomach
illness, and nobody above 400 for more than a few hours.

**Bounds.** A person whose glucose leaves 40 to 400 mg/dL is flagged. The population is read against Livia's own
rates at her sensor's floor and ceiling, 0.07 % and 0.12 % of her pump time, rather than against zero.

## Running it

On a CUDA card (an 11 GB 2080 Ti is enough for 512 people over 14 days):

```bash
# realism by delivery mode and age group, and the 40 to 400 bound; --dump also saves every series
uv run python -m synthetic.gpu.check --people 512 --days 14 --dump --out data/output/gpu_check

# calibration grid against MetaboNet's medians by delivery mode (or --target livia)
uv run python -m synthetic.gpu.calibrate --people 512 --days 14 --grid GRID3 --target metabonet --out data/output/gpu_calibration

# the GPU behaviour against the generator's own CPU loop, person by person
uv run python -m synthetic.gpu.parity --help

# a counterfactual training population: 20,000 people over 90 days, one file per person, with branches
uv run python -m synthetic.gpu.population --people 20000 --days 90 --out data/output/population
```

**The population** (`synthetic.gpu.population`) saves each person's body at chosen moments and, from each saved
state, runs two four-hour futures side by side: the inputs exactly as the body received them, and the same inputs
with one action changed, open loop. The changes are a planned meal bolus scaled by 0, 0.5, 1.5 or 2, a planned meal
scaled by 0, 0.5 or 1.5, and boluses of 0.5 to 5 U or meals of 10 to 80 g added at random moments. Both futures carry
the same sensor noise, so their difference is the effect of that one change on that body at that moment. The
unchanged future reproduces the factual run to within 1e-6 mg/dL (`replay_diff` in every file, and a test). Each
file holds the factual series (sensor and true glucose, insulin delivered, carbohydrate eaten and logged), the
person's true and used carb ratio and correction factor, and every branch with its change and both traces.

The tests run on the CPU: `uv run pytest tests/test_gpu_simulator.py`.

## Where it stands (3 December 2026)

- The imperfect behaviour runs on loop, pump and injections.
- A bug in the generator's automatic bolus was found and fixed here. When a loop target sat above 170 mg/dL, as
  illness made it, the bolus could be negative. That froze the simulated person's insulin for good, and glucose
  climbed past 1,000 mg/dL. Since the fix the worst of 512 people peaks at 574 mg/dL, and time outside 40 to 400
  matches Livia's sensor rates. The same fix is in the generator (`generators.uva_padova`).
- Calibration on the fixed simulator (grids 3 to 6) set the meals, missed boluses, carb-counting error, dosing and
  the loop's ceiling now in `simulation.yaml`. They match MetaboNet's medians by delivery mode on both sides, with
  time below 70 at 2.2, 2.9 and 3.2 % (MetaboNet 2.3, 3.3, 3.8) and above 250 at 4.8, 6.5 and 9.5 % (5.5, 8.3, 9.5). The
  sensor sits at 40 or 400 at Livia's own rates on a loop and a pump, and about twice them on injections.
- The population generator writes the counterfactual training data with this behaviour.
- Grid 7 (5 December) recalibrated the meals, bolus timing and the treatment of lows with the rescue gut on; that
  setting passes the whole-population realism gate on two seeds ([ADDITIONS.md](ADDITIONS.md)). A logged-only
  isolated correction still lowers glucose about half as much per unit as in MetaboNet (19 against 38 mg/dL in three
  hours), because in half of those windows the simulated person ate carbohydrate they did not log; in windows with
  none eaten the drop matches MetaboNet. The fix belongs in the logging settings.
- Still to come: eating styles and body clocks (three meals, grazers, irregular eaters, early and late risers), a
  graded illness with stomach bugs and sick-day behaviour, and stage 2.

## Modules

| Module | What it does |
|---|---|
| `synthetic.gpu.patient` | The UVA/Padova patient of simglucose in PyTorch, batched |
| `synthetic.gpu.generator_behaviour` | The generator's own behaviour on the GPU: the plan, the loop, corrections, rescues |
| `synthetic.gpu.life` | Imperfect people with three ways of delivering insulin |
| `synthetic.gpu.stats` | Daily statistics of glucose, insulin and meals, shared with the real-data comparison |
| `synthetic.gpu.check` | Realism by delivery mode and the 40 to 400 bound |
| `synthetic.gpu.calibrate` | Grid calibration against MetaboNet or Livia |
| `synthetic.gpu.parity` | The GPU behaviour against the generator's CPU loop |
| `synthetic.gpu.population` | A counterfactual training population with branches, one file per person |
