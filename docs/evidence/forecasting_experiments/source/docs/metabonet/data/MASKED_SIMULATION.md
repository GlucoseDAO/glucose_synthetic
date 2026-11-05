# The masked simulation: the annual input's shape, with answers we hold

**The masked simulation lets a model be scored on the annual file's conditions before it is
submitted.** It is cut from `test.parquet` and masked the way the organisers masked the annual
input. The annual file hides four hours of glucose after each forecast origin, those hidden
blocks sit in the history of later origins, and the study name is anonymous. The difference is
that we hold the true glucose at every simulated origin, so the simulation can be scored and the
annual file cannot. The files live in `data/input/metabonet/masked_simulation/`, which git tracks
through LFS. `scripts/build_masked_simulation.py` rebuilds them from `src/metabonet/masked_simulation.py`,
and the same seed gives the same files.

**The iLet target set on Hugging Face is not an alternative to this file.** Its origins sit on a 15-minute grid and only 14.5 per cent of them satisfy the sandbox rules every annual origin satisfies, so it cannot stand in as the annual proxy; what it does measure, and what this file cannot, is how much harder the annual cohort itself is. The comparison is [COMPETITION_HF_VS_MASKED_SIMULATION.md](COMPETITION_HF_VS_MASKED_SIMULATION.md).

## Who is in it, and why only them

**Every one of the annual file's 90 people is from IOBP2, so the simulation takes only IOBP2
people from the test split.** The annual file names no study, but its devices give it away. It
has a Beta Bionics iLet pump running the bionic-pancreas algorithm, a Dexcom G6 sensor, meal
announcements without carbohydrate amounts, and no steps or heart rate. In the test split only
IOBP2 has that combination. The next closest studies, DCLP3, DCLP5 and Flair, run a different
pump and record no meals at all. The toolkit's own origin rules need a meal in the 24 hours
before an origin, so those studies could not supply a single origin under the annual rules.
Adding Loop or ReplaceBG would bring carbohydrate grams and other pumps, which the annual file
has none of.

The cost is size. The test split holds 62 IOBP2 people and the annual file holds 90. One masking
of the 62 gives about 1,370 origins, against the annual 2,228. So the build writes two
**realizations**. Each is a complete annual-shaped file over the same 62 people, masked with
independent random draws, and together they hold 2,753 origins. The two draws share people, so
their origins are not independent evidence. Read the second realization as a check that a result
does not hang on where the masks happened to fall, not as a doubling of the sample.

**33 of the 62 people are new and 29 are known.** A known person's earlier record is in
`train.parquet`. Every annual person is new, so the new-people number is the one that predicts
the annual score. The known people stay in the files, and the scorer reports them separately.

## How the masks are placed

The annual origins follow the toolkit's three sandbox rules, and every one of the 2,228 passes
them exactly. Over the 24 hours before the origin there is no glucose gap longer than 30
minutes, no run of zero or missing insulin longer than two hours, and at least one meal
announcement. The origin itself holds a reading, and so does each of the four target steps. On
top of those rules, the 24-hour history of an origin never reaches into an earlier hidden window.
That puts consecutive origins at least 28 hours apart, and the annual file reaches that minimum.

The organisers did not take the first qualifying row after those 28 hours. They passed over a
median of about 80 qualifying five-minute rows first, with a long tail, while each person's first
origin is almost always the first qualifying row. The simulation measures that skip on the annual
file and draws from it: each origin passes over as many qualifying rows as a randomly chosen
annual origin did. Each test person's own data then sets how far apart the masks land. This
beat two alternatives: drawing the annual gap in hours and taking the next qualifying row, and
snapping a drawn gap to the nearest qualifying row. Both of those drifted further from the
annual spacing.

Each hidden window is the organisers' layout: `-2` at 30, 60, 90 and 120 minutes, `-1` at the
other 44 steps, and real readings again after four hours. Covariates stay visible inside the
window, as they are in the annual file. Columns the annual file leaves empty are empty here too,
even where the test split has values, so a model cannot score better by reading them
(`age_of_diagnosis`, `ethnicity` and the trial dates). The study name becomes
`masked_simulation` and each person gets an anonymous id.

## How close it comes

**The history a model sees at a simulated origin matches the annual file closely.** About half
the origins in both have at least two days since the previous hidden block. A 48-hour history
holds an earlier hidden block at about 45 per cent of origins in both. The median time between
origins is 54 hours against 55. The main gap is in the tails of the spacing: the simulation has
fewer spacings just above the 28-hour minimum and fewer very long ones. The test people's data
has fewer gaps than the annual people's, and that is also why a bridged 48-hour history (one
with no real gap) is a little rarer here.

The figures below are from realization r1. The full structure reports for both realizations are
`structure_r1/STRUCTURE.md` and `structure_r2/STRUCTURE.md` in the data folder, and they are
written by the same script as [ANNUAL_MASKED_STRUCTURE.md](ANNUAL_MASKED_STRUCTURE.md).

| What | Annual | Simulation r1 |
|---|---:|---:|
| People | 90 | 62 (33 new) |
| Origins | 2,228 | 1,362 (925 on new people) |
| Median hours between consecutive origins | 55 | 54 |
| Origins with at least 2 days since the previous hidden block | 52% | 53% |
| Origins whose 48-hour history holds an earlier hidden block | 45% | 44% |
| Origins whose 72-hour history holds an earlier hidden block | 65% | 67% |
| Origins with a 48-hour history free of real gaps | 68% | 62% |
| Glucose rows missing outside the hidden windows | 23% | 17% |
| Insulin recorded at every step of the 24 hours before the origin | 27% | 27% |
| A bolus in the 2 hours after the origin | 71% | 78% |

## What differs and cannot be matched

- **The people are older.** The annual median age is 17 and the simulation's is 31, because
  IOBP2's test people include more adults. The simulation has 23 people under 18, where the
  annual file has 47.
- **No one has a recorded gender**, because the test split carries none for IOBP2, while every
  annual person has one.
- **Meals read `Meal`, not a size.** The annual file labels each meal `Usual`, `More than usual`
  or `Less than usual`. MetaboNet's IOBP2, in training and test alike, labels every one `Meal`.
  The rate matches: 2.7 announcements a day in both.
- **`included_in_eval` is drawn, not measured.** The organisers do not document the flag. Each
  simulated person takes the offset from the start of the record to the first flagged row from a
  randomly chosen annual person, so the column has the annual shape. It means nothing more than
  that.

## How to use it

Run a model on a realization exactly as on the annual file, then score it:

```bash
uv run glucose metabonet submit-annual --run-dir <run> \
  --masked data/input/metabonet/masked_simulation/masked_r1.parquet \
  --template data/input/metabonet/masked_simulation/template_r1.parquet \
  --out data/output/metabonet/masked_simulation/<run>_r1.parquet
uv run python scripts/score_masked_simulation.py \
  --pred data/output/metabonet/masked_simulation/<run>_r1.parquet
```

The scorer prints MARD, DTS zone A and RMSE at each horizon for all people, new people and known
people. Quote the new people. Add `--record --label <leaderboard label>` and the table is written
to `docs/metabonet/results/masked_simulation.csv`. LEADERBOARD.md then shows that row's
new-people MARD and DTS-A in its masked-simulation columns, averaged over the realizations
recorded, and DASHBOARD.md's headline reads the same file.

`scripts/masked_sim_batch.py` does all of this for many rows at once. It takes each label's
run directory from `leaderboard.csv`, submits every realization, rebuilds a blend from its
components, scores, and records. `--top N` selects the N best candidate rows by four-horizon
average, `--jepa N` the N best end-to-end JEPA forecasters, `--unmasked` adds the unmasked pass,
and `--list` prints the selection without running anything. On the server it runs as
`slurm/masked_sim.sbatch` (ledger rows W32.0a and W32.0b).

A forecaster trained with `--gap-mode` (ConvTransformer, Chronos-2 or Zeus) also has a
two-sided score: the hidden four hours predicted with the glucose recorded after them given, as
the inpainters are scored. `submit-annual` and the batch above serve it forward only, so the
two-sided score comes from its own command:

```bash
uv run glucose metabonet gap-sim --run-dir <run> \
  --out data/output/metabonet/masked_simulation/gap_sim.csv   # r1 and r2; --realization to pick one
```

It builds each origin's window the way the trainer's full corrected-iLet inpaint reading does, so
the two are one input path: run over the iLet pair, it reproduced R.32's recorded 9.47 average
MARD (9.4725, all 3,173 origins). It appends one row per people group (all, known, new) and
horizon to the CSV, with the checkpoint's hash and the number of origins that had no finite
forecast and were filled with their last reading, and keeps the submission beside it. Nothing
is recorded on the leaderboard or in `masked_simulation.csv`. A run that did not train gap mode
is refused.

To price the holes, score the same origins with nothing hidden. `unmasked.parquet` holds the same
people, ids and columns with the glucose as recorded, and the sandbox `submit` reads it with a
realization's template. Pass it `--gap-fill ffill`, because `submit-annual` holds the last reading
across a gap by default and the sandbox `submit` draws a line across it; with different fills the
difference between the two passes would also carry the change of fill. `scripts/masked_sim_batch.py`
passes one `--gap-fill` to both submits and records it with each pass.

```bash
uv run glucose metabonet submit --run-dir <run> --gap-fill ffill \
  --test data/input/metabonet/masked_simulation/unmasked.parquet \
  --template data/input/metabonet/masked_simulation/template_r1.parquet \
  --out data/output/metabonet/masked_simulation/<run>_unmasked_r1.parquet
uv run python scripts/score_masked_simulation.py --realization r1 \
  --pred data/output/metabonet/masked_simulation/<run>_unmasked_r1.parquet
```

The masked score minus the unmasked score is what the hidden blocks cost that model. A model
that reads 24 hours or less scores the same on both, because no 24-hour history reaches an
earlier block. The SugarOne starting checkpoint does exactly that: 17.86 MARD at 60 minutes on
r1's new people, masked or not. That also shows the submit path reads nothing after the origin.

To rebuild, which takes seconds:

```bash
POLARS_MAX_THREADS=8 nice -n 10 uv run python scripts/build_masked_simulation.py
```

`manifest.json` in the data folder records the inputs' hashes, the seeds, each realization's
origin counts and spacing, and the hash of every file written. `people.parquet` maps each
anonymous id to its test-split person and says whether that person is known.
