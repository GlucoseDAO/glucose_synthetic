"""Registry for synthetic cohort generator backends."""
from __future__ import annotations

from synthetic.generators.base import GeneratorBackend

DEFAULT_GENERATOR = "uva-padova-s2008"
_ALIASES = {
    "simglucose": DEFAULT_GENERATOR,
    "uva-padova": DEFAULT_GENERATOR,
}


def _uva_padova() -> GeneratorBackend:
    from synthetic.generators import uva_padova

    return GeneratorBackend(
        name=DEFAULT_GENERATOR,
        description="simglucose implementation of the UVA/Padova S2008 model",
        load_config=uva_padova.Tuning.from_json,
        generate=uva_padova.generate,
        simulate_cohort=uva_padova.simulate_cohort,
        preload=uva_padova._preload_tables,
        perturb=uva_padova.perturb_tuning,
    )


def available_generators() -> tuple[str, ...]:
    """Canonical backend names accepted by the synthetic CLI."""
    return (DEFAULT_GENERATOR,)


def get_generator(name: str) -> GeneratorBackend:
    """Resolve a canonical name or a documented compatibility alias."""
    canonical = _ALIASES.get(name, name)
    if canonical == DEFAULT_GENERATOR:
        return _uva_padova()
    choices = ", ".join(available_generators())
    raise ValueError(f"unknown synthetic generator {name!r}; available: {choices}")
