# Review-package validation

Date: 5 November 2026.

## Public two checkpoint review

The sole public review entry point is:

```powershell
uv run --group kronlstm-windows python scripts/review_physiology.py
```

This exact command was executed successfully on all 3,013 frozen origins from
88 people. It ran only R.119 scratch and R.120 pretrain, validated their input
and checkpoint hashes, and reproduced 2/4 versus 4/4 directional sign passes.
All four route and dose outcomes, accuracy tradeoff, CSV/JSON and curves are
published under `docs/results/physiological_response/`.

The focused software suite now passes **45 tests with one optional skip**,
including new guards against changing the fixed model pair, using wrong weights
or publishing a multi-model comparison as the public test. The research checks
below are retained as background evidence rather than additional public tests.

The short DOCX is two pages, following the supplied reference's A4 geometry,
title/headings, prose and comparison-table patterns. Native Word-backed packaged
rendering, every-page visual inspection and a reference/final diff were completed.
All preserve-only template parts remain byte-identical, and the source template
hash is unchanged. Yellow editorial highlights were removed intentionally.
The full report is retained at `docs/research/SYNTHETIC_MODELING.md` and linked from
the DOCX using a relative repository link.

## Supporting verification

The focused suite passes **45 tests with one optional skip**:

```powershell
.venv/Scripts/python.exe -m pytest tests/test_review_public.py tests/test_milestone9.py tests/test_past_only_probe.py tests/test_synthetic_missingness.py tests/test_synthetic_cli.py tests/test_physio_features.py tests/test_physio_channels.py -q -p no:cacheprovider --tb=short
```

The optional skip is Tidepool curve parity. Tests protect the fixed model pair,
pinned hashes, past-only inputs, event units, paired statistics and preservation
of negative accuracy findings. Archived replay verifies 169 source hashes and
reproduces 24 model/cohort records. Supporting multi-model comparisons remain in
the full analysis. Input, source and weight checks are repeated after relocation;
stored predictions are republished without another inference run.

No new training, streaming-model inference, yearly-data regeneration,
untouched-person evaluation or training-seed replication was performed.
Private predictions remain outside Git. Artifact verification is recorded in
[ARTIFACTS.md](ARTIFACTS.md).
