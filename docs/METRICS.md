# Board metrics: definitions, ranking, tie-breaks

What the MetaboNet leaderboard actually computes, so a local number can be
compared against a board row without re-deriving it from the Space each time.

## Provenance

Read off the leaderboard Space's own source, not from a paper or a summary:

| | |
|---|---|
| Space | `MetabonetGlucose/leaderboard` |
| Commit | `440cf098ae95f07e9559600f3d18d7be8627cd55` |
| Last modified | 2026-09-09 |
| Files | `evaluate.py` (scoring), `config.py` (columns, rounding), `app.py` (view + ranking) |

```bash
curl -sS "https://huggingface.co/spaces/MetabonetGlucose/leaderboard/raw/main/evaluate.py"
```

The backing dataset `MetabonetGlucose/leaderboard-data` is private (it stores
contact emails), so the Space source is the only public statement of the rules.
Re-check after any Space update — diff the DTS block against
`src/common/metrics.py`:

```bash
curl -sS "https://huggingface.co/spaces/MetabonetGlucose/leaderboard/raw/main/evaluate.py" \
  | sed -n '/^def _calculate_dts_zone_counts/,/^    }/p'
```

## Horizons and columns

`HORIZONS = [30, 60, 90, 120]` minutes. A submission carries `pred_{h}`; ground
truth carries `target_{h}`; the join keys are `id`, `source_file`, `date`.

The board's own default view is **Average**; every command in `AGENTS.md` and
`scripts/fetch_live_leaderboard.py` defaults to **60**. Compare like with like.

## Which rows count

Per horizon, `valid_mask = ~(isnan(target_{h}) | pred_missing)` — a row with a
NaN target is dropped from that horizon's denominator, it is not scored as an
error. `pred_missing` covers NaN and the strings `""`, `n/a`, `na`, `nan`,
`none`, `null` (case-insensitive).

A `pred_{h}` column is all-or-nothing: partially filling one is rejected with
*"Column 'pred_{h}' is partially filled"*. At least one horizon must be fully
populated, or the submission is rejected outright. Horizons left entirely N/A
score `NaN` and simply do not rank at that horizon.

## Formulas

All four are computed per horizon over the valid rows, then **rounded to 2
decimals** — rounding happens in `_finalize_scores`, before anything is averaged
or sorted.

**DTS Error Grid.** The eight boundary lines *are* the specification; `ref` is
the true glucose, `pred` the prediction, both mg/dL:

```python
b_up = np.where(ref <= 50, 60,   (540 / 450) * (ref - 50) + 60)
c_up = np.where(ref <= 50, 86.5, (513.5 / 297) * (ref - 50) + 86.5)
d_up = np.where(ref <= 50, 124,  (476 / 191) * (ref - 50) + 124)
e_up = np.where(ref <= 50, 179,  (421 / 117) * (ref - 50) + 179)

b_low = np.where(ref <= 62.5, 0, (430 / 537.5) * (ref - 62.5) + 50)
c_low = np.where(ref <= 97.5, 0, (257 / 502.5) * (ref - 97.5) + 50)
d_low = np.where(ref <= 153,  0, (147 / 447) * (ref - 153) + 50)
e_low = np.where(ref <= 238,  0, (76 / 362) * (ref - 238) + 50)

zone_a = (pred <= b_up) & (pred >= b_low)
```

`DTS_A_ZONE_PERCENT = count(zone_a) / count * 100`. Higher is better. Zones B–E
follow the same nesting and are stored but not displayed.

**MARD** — mean absolute relative difference, in percent, over rows where the
target is non-zero:

```
MARD = mean(|pred - true| / true  over  true != 0) * 100
```

The denominator is `true`, not `|true|`, and rows with `true == 0` are excluded
from both numerator and the count. Lower is better.

**RMSE** — `sqrt(sum(err^2) / count)`, mg/dL, over the same valid rows. Lower is
better.

**MAE** — `sum(|err|) / count`. Computed and stored, but hidden on the board
(`ENABLE_ADDITIONAL_LEADERBOARD_METRICS = False` in `config.py`), along with DTS
zones B–E.

## The Average view

```python
averaged[metric] = df[[f"{metric}_{h}" for h in HORIZONS]].mean(axis=1, skipna=False)
```

Two consequences worth knowing:

- It averages the **already-rounded** per-horizon values, not the raw sums.
- `skipna=False` means a submission missing any one of the four horizons gets
  `NaN` and is dropped from the Average view entirely. That is why the sandbox
  board shows 33 rows at horizon 60 and 31 at Average (checked 2026-09-13).

## Ranking and tie-breaks

Direction per metric:

| Metric | Sort |
|---|---|
| `DTS_A_ZONE_PERCENT` | descending |
| `MARD` | ascending |
| `RMSE` | ascending |

The chosen metric leads; the other two break ties in a fixed order, and the
submission timestamp breaks a full tie **ascending**, so the earlier submission
wins:

| Ranked by | Sort keys, in order |
|---|---|
| DTS A Zone Percent | DTS-A ↓, RMSE ↑, MARD ↑, Timestamp ↑ |
| MARD | MARD ↑, RMSE ↑, DTS-A ↓, Timestamp ↑ |
| RMSE | RMSE ↑, MARD ↑, DTS-A ↓, Timestamp ↑ |

`na_position="last"`: a missing metric sinks rather than winning.

**Sorting sees more precision than the table shows.** Ranks are assigned on the
2-decimal values (Average: on the unrounded mean of them); the displayed cells
are rounded to **1** decimal afterwards, in `_format_display_dataframe`. Two
rows both showing `86.8` are not tied — they differ in the hundredths. Do not
infer a tie-break from the rendered table.

## Where our implementation lives

`src/common/metrics.py` — `calculate_dts_error_grid`, `calculate_mard`,
`calculate_rmse`. The zone boundaries, the MARD zero-exclusion and the 2-decimal
rounding match the Space line for line (verified 2026-09-13 against the commit
above).

`mae_rmse_mard` in the same module is the **training-loop** variant, not the
board's: it uses `abs(y_true)` in the MARD denominator and does not round.
Identical for positive glucose, but score a submission with
`calculate_mard` / `calculate_rmse`, not with this one.

`scripts/fetch_live_leaderboard.py` reads the live board itself; `glucose
metabonet record` writes our own rows under `docs/metabonet/results/`.

## Where the toolkit and the Space disagree

`src/common/metrics.py` was copied from the submission toolkit's `metrics.py`,
but the toolkit and the Space are not the same program, and they differ in one
degenerate case:

| Case | Toolkit `calculate_mard` | Space `_finalize_scores` | Ours |
|---|---|---|---|
| No non-zero reference | `0.0` | `NaN` | `NaN` |

The Space is what actually scores a submission, and `0.0` puts an unmeasurable
result in the *best* bucket of a MARD ranking, so we follow the Space. Decided
2026-09-14; the toolkit comparison tests do not cover this case, so nothing
upstream is contradicted by the choice.

## Resolved

**The NaN-target mask.** `score_submission` used to score every row it was given,
while the board drops rows whose `target_{h}` is missing. Fixed 2026-09-14: the
scorer now applies the same mask, reports `n_dropped_missing_target`, and names
the exclusion in the report rather than quietly shrinking the denominator.

On the live `targets.parquet` this changes nothing — all 2,648,987 rows have a
target at every one of the four horizons (checked 2026-09-14). The divergence was
latent, not active; it is fixed because the board's contract allows missing
targets and the annual holdout is a different file.

## Getting the toolkit onto a machine

`glucose metabonet score` and the toolkit-comparison tests need a checkout of
`replicahealth/glucose-prediction-submission-toolkit`. It is resolved per machine,
in order: `$METABONET_TOOLKIT_DIR`, then a checkout sitting next to this
repository, then one pre-existing Windows location kept purely so that setup does
not break. Configure the env var or use a sibling checkout — the Windows entry is
a courtesy fallback, not a default. See `default_toolkit_dir()` in
`src/metabonet/submit.py`; when it cannot resolve, the CLI prints
`toolkit_dir_hint()` alongside the missing path.

Its parquets are Git LFS, so the checkout needs `git-lfs` present **before** the
files are materialized:

```bash
git clone https://github.com/replicahealth/glucose-prediction-submission-toolkit.git
cd glucose-prediction-submission-toolkit
git lfs install --local     # repo-local hooks; leaves the global config alone
git lfs pull
```

Three files come through LFS: `data/live_leaderboard/targets.parquet` and
`template.parquet`, and `data/annual_competition/template.parquet`.

If the clone happened without `git-lfs`, the working tree holds pointer files
and polars fails with *"File out of specification: The file must end with
PAR1"*. Installing `git-lfs` afterwards and running `git lfs install --local`
then `git checkout -- .` replaces them in place; no re-clone needed. Check with:

```bash
git lfs ls-files          # every tracked binary
head -c 4 data/live_leaderboard/targets.parquet   # "PAR1" = real, "vers" = pointer
```
