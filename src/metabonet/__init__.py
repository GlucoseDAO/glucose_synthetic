"""MetaboNet parquet adapter, train, submit, and score."""
from __future__ import annotations

# No re-exports. This package is an application, not a published API: every symbol is imported
# from the module that defines it. The re-exports that used to live here pulled `metabonet.train`
# and `metabonet.submit`, and with them torch, into every `import metabonet.<anything>`, so
# recording a leaderboard row spent ~6 s importing a trainer it never called (2026-09-19).
