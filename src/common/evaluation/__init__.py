#!/usr/bin/env python3
"""Shared evaluation package: covariates, inference helpers, and glucose evaluate APIs.

Backward-compatible imports (``from common.evaluation import X``) re-export the
legacy helpers from ``core``. Newer Phase-3 APIs live in sibling modules
(``types``, ``runner``, ``comparison``, …).
"""
from __future__ import annotations

# No re-exports (see the note in metabonet/__init__.py): `from common.evaluation.config import …`
# used to run this file, which imported `common.evaluation.core`, which imported torch. Import
# from the defining module: common.evaluation.core, .device, .types, .runner, .config.
