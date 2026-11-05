"""Shared plumbing for open-weight foundation-model zero-shot arms (T6).

Every foundation-model package supplies one object -- a ``WindowPredictor`` --
and reuses :func:`common.fm.zeroshot.run_fm_zeroshot` for everything else, so a
CITRAS-FM row and a t0 row are scored on exactly the origins a SugarOne row is.

**Nothing is re-exported here, deliberately.** This module used to pull
``common.fm.zeroshot`` eagerly, and that module imports ``common.data.metabonet`` ->
``metabonet`` -> ``metabonet.train``. Every FM package reaches this one for its
pinned weights revision (``common.fm.weights``), so the eager import meant the
cheap manifest lookup dragged in the whole training package -- and once
``metabonet.train`` could reach a family spec, the loop closed. It closed only
when a process entered through ``common.fm``, which no test did, so it passed the
suite and killed a SLURM job twelve seconds in (5792906, 2026-09-14).

Import from where the symbol lives: ``common.fm.weights`` for the registry,
``common.fm.zeroshot`` for the shared runner. This package is an application
member, not a published API, so it curates no ``__all__``
(see AGENTS.md, *Coding standards*).
"""
from __future__ import annotations
