# Synthetic glucose and hybrid modeling

This repository implements Padova/S2008 and extended-Hovorka synthetic glucose
generation and the Milestone 9 physiological modeling study.

The short milestone report is supplied separately to reviewers.
The [full research report](docs/research/SYNTHETIC_MODELING.md) retains the complete
experiment history, accuracy comparisons, methods and limitations.

## Public review test

Run from the repository root in the prepared review environment:

```powershell
uv run --group kronlstm-windows python scripts/review_physiology.py
```

This is the only public review comparison: **default KronLSTM (R.119 scratch)**
versus **the selected synthetic pretrain (R.120)**. It reruns the original GPU
kernels on the same 3,013 one-day histories from 88 people, with every future input
withheld and memory reset at every origin. Checkpoint and input hashes are pinned.

The selected synthetic checkpoint passes 4/4 directional-response checks versus
2/4 for the default model. The contribution is more consistent responses to
carbohydrates and insulin; improved forecast accuracy is not claimed.

Results: [comparison table](docs/results/physiological_response/COMPARISON.md),
[CSV](docs/results/physiological_response/comparison.csv),
[JSON](docs/results/physiological_response/comparison.json), and response curves beside them.
The test retains every route, dose check and the forecasting accuracy tradeoff.

The [review guide](docs/physiology_review/README.md) lists the supplied artifacts and
runtime prerequisites. Checkpoints and participant-level data are outside Git.
Existing research helpers and archived comparisons support the full analysis;
they are not additional public review tests.

## Synthetic data

The [yearly delivery](docs/synthetic/YEARLY_INTERMEDIATE_DATASETS.md) contains
96,497,280 retained five-minute rows across 1,198 exported histories, including
471 complete yearly histories. Four delivered pools passed nine broad development
realism checks. Body/profile templates are reused; the checks are development
diagnostics rather than proof of clinical equivalence or forecasting benefit.

Padova refers to the open S2008/simglucose implementation. Exact configurations,
checksums and quality filters are in the
[dataset manifest](docs/synthetic/YEARLY_INTERMEDIATE_DATASETS.json).

```bash
uv run glucose synthetic generate --help
uv run glucose synthetic realism --help
uv run glucose embed compare --real data/input/metabonet/train.parquet --synthetic data/input/synthetic/cohort.parquet
```

Generator code lives in `src/synthetic/`; `src/metabonet/` retains the past-only
forecasting consumer. Train with `uv run glucose metabonet train`. See the
[synthetic documentation index](docs/synthetic/README.md) and
[competition lessons](docs/COMPETITION_LESSONS.md) for historical context.

The [GPU simulator](docs/synthetic/GPU_SIMULATOR.md) (`synthetic.gpu`) runs the UVA/Padova patient for thousands of
people at once, with people who dose late, forget, stack corrections, over-treat lows and fall ill, on a closed
loop, an open-loop pump or injections, checked against real records by delivery mode.

See the [documentation index](docs/README.md) for methods, research and evidence.
