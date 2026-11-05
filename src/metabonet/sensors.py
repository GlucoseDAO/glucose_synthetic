"""What we know about the CGM sensors in MetaboNet, as constants shared by scripts and trainers."""
from __future__ import annotations

#: Maximum wear in hours on each model's label, as far as we know it. This is not measured;
#: ``scripts/sensor_sessions.py`` prints the measured modal session length beside it, and a
#: disagreement is a finding (ledger D33.S, docs/metabonet/data/SENSOR_SESSIONS.md).
NOMINAL_WEAR_HOURS: dict[str, float] = {
    "Dexcom G6": 240, "Dexcom One": 240, "Dexcom G5": 168, "Dexcom G4": 168,
    "Guardian 3": 168, "Medtronic Guardian 4": 168, "Medtronic Enlite": 144,
    "FreeStyle Libre 2": 336, "Abbott Libre": 336,
}
